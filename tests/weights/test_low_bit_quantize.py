# --quantize-method: clip and rotate at toy dimensions, from the layer to the saved file, LoRA and the CLI.

import json
import sys
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_saver import LoRASaver
from mflux.models.common.quantization.low_bit import LowBitQuantizer, RotatedQuantizedLinear, StoredQuantization
from mflux.models.common.quantization.low_bit_search_kernel import LowBitSearchKernel
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.state.training_spec import LoraTargetSpec
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights, MetaData
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.common.weights.saving.saved_model_info import SaveTarget
from mflux.models.flux2.cli import flux2_generate
from mflux.models.flux2.flux2_initializer import Flux2Initializer
from mflux.models.flux2.variants import Flux2Klein

pytestmark = pytest.mark.fast

OUT, IN, GROUP = 128, 512, 64
METHODS = LowBitQuantizer.METHODS


class Block(nn.Module):
    # wide can be rotated, narrow (128 inputs) cannot, and embed is not a Linear.
    def __init__(self):
        super().__init__()
        self.wide = nn.Linear(IN, 128, bias=True)
        self.narrow = [nn.Linear(128, 128, bias=False)]
        self.embed = nn.Embedding(8, 128)
        self.norm = nn.RMSNorm(128)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(self.narrow[0](nn.gelu(self.wide(x))) + self.embed(mx.array([3])))


class Tiny(nn.Module):
    # One block in a list, as a transformer has them, and a head outside the list, which a method keeps at 8 bits.
    def __init__(self):
        super().__init__()
        self.blocks = [Block()]
        self.head = nn.Linear(128, 128, bias=False)

    wide = property(lambda self: self.blocks[0].wide)
    narrow = property(lambda self: self.blocks[0].narrow)
    embed = property(lambda self: self.blocks[0].embed)

    def __call__(self, x: mx.array) -> mx.array:
        return self.head(self.blocks[0](x))


class TinyDefinition:
    @staticmethod
    def get_components():
        return [
            ComponentDefinition(name=name, hf_subdir=name, mapping_getter=None) for name in ("transformer", "other")
        ]

    @staticmethod
    def get_download_patterns():
        return ["*/*.safetensors", "*/*.json"]

    @staticmethod
    def get_tokenizers():
        return []

    @staticmethod
    def quantization_predicate(path, module):
        return hasattr(module, "to_quantized")


def _weight(seed: int = 0, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    # Gaussian with a few outliers, as transformer weights have.
    mx.random.seed(seed)
    weight = mx.random.normal((OUT, IN)) * 0.04
    return mx.where(mx.random.uniform(shape=(OUT, IN)) < 0.01, weight * 6, weight).astype(dtype)


def _layer(method: str, bits: int = 3, bias: mx.array | None = None) -> nn.Module:
    return LowBitQuantizer.quantize_linear(_weight(), bias, method, group_size=GROUP, bits=bits, dtype=mx.bfloat16)


def _decoded(layer: nn.Module) -> mx.array:
    # The weight that the matmul applies. Scales go to float32 first: mx.dequantize multiplies in their dtype.
    if isinstance(layer, RotatedQuantizedLinear):
        return layer.dense_weight(dtype=mx.float32)
    scales, biases = layer.scales.astype(mx.float32), layer.biases.astype(mx.float32)
    return mx.dequantize(layer.weight, scales, biases, group_size=layer.group_size, bits=layer.bits)


def _error(weight: mx.array, approximation: mx.array) -> float:
    return mx.linalg.norm((weight.astype(mx.float32) - approximation).reshape(-1)).item()


def _tiny_weights() -> dict:
    source = Tiny()
    source.wide.weight = _weight()
    return source.parameters()


def _applied(weights: dict, bits: int | None, methods: dict | None = None, stored: int | None = None) -> dict:
    models = {"transformer": Tiny(), "other": Tiny()}
    loaded = LoadedWeights(components=dict(weights), meta_data=MetaData(quantization_level=stored))
    WeightApplier.apply_and_quantize(loaded, models, bits, TinyDefinition, quantize_methods=methods)
    return models


def _same_parameters(a: nn.Module, b: nn.Module) -> bool:
    left, right = dict(tree_flatten(a.parameters())), dict(tree_flatten(b.parameters()))
    return left.keys() == right.keys() and all(
        left[k].dtype == right[k].dtype and mx.array_equal(left[k], right[k]).item() for k in left
    )


# --- the layers ---


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("method", METHODS)
def test_layer_output_equals_the_dense_fake_quant_reference(method, bits):
    mx.random.seed(1)
    bias, x = mx.random.normal((OUT,)), mx.random.normal((2, 5, IN))
    layer = _layer(method, bits, bias)
    reference = x @ _decoded(layer).T + bias
    assert mx.allclose(layer(x), reference, atol=2e-4, rtol=1e-4)
    # The reference itself is the source weight, not a rotated or shuffled one.
    assert _error(_weight(), _decoded(layer)) < _error(_weight(), mx.zeros((OUT, IN))) * 0.6


@pytest.mark.parametrize("bits", [3, 4, 8])
def test_clip_never_makes_a_group_worse_and_rotate_beats_it_on_outliers(bits):
    weight = _weight()
    plain = nn.Linear(IN, OUT, bias=False)
    plain.weight = weight
    stock = _decoded(plain.to_quantized(GROUP, bits))
    clip, rotate = (_decoded(_layer(method, bits)) for method in METHODS)
    source = weight.astype(mx.float32)
    group_errors = [((source - w) ** 2).reshape(OUT, -1, GROUP).sum(-1) for w in (stock, clip)]
    assert mx.all(group_errors[1] <= group_errors[0] * (1 + 1e-5))
    assert _error(weight, rotate) < _error(weight, clip) < _error(weight, stock)


@pytest.mark.parametrize("method", METHODS)
def test_the_search_does_not_shrink_the_weight(method):
    # A least-squares scale answers about 3% too low at 3 bits. Every layer does, so on FLUX.2 klein 4B the output
    # came out weaker than with the stock layers, and the images pale, although each weight was closer.
    weight = _weight().astype(mx.float32)
    gain = (weight * _decoded(_layer(method))).sum() / (weight * weight).sum()
    assert abs(gain.item() - 1) < 0.005


def test_constant_groups_stay_exact():
    weight = mx.broadcast_to(mx.array([0.0, 0.5, -2.0, 0.25])[:, None], (4, IN))
    layer = LowBitQuantizer.quantize_linear(weight, None, "clip", group_size=GROUP, bits=3, dtype=mx.bfloat16)
    assert mx.allclose(_decoded(layer), weight)


@pytest.mark.skipif(not LowBitSearchKernel.supports(GROUP), reason="the kernel needs Metal")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_the_metal_search_gives_the_same_bits_as_the_reference(monkeypatch, bits, group_size, dtype):
    # Not only close: a stored model must not depend on which of the two made it.
    weight = _weight(dtype=mx.float32)
    weight[0] = 0.0
    weight[1] = -0.3
    weight[2] *= 1e-6
    weight = weight.astype(dtype)
    found = LowBitQuantizer.search(weight, group_size, bits, dtype)
    monkeypatch.setattr(LowBitSearchKernel, "supports", lambda group_size: False)
    reference = LowBitQuantizer.search(weight, group_size, bits, dtype)
    for part, expected in zip(found, reference, strict=True):
        assert (part.shape, part.dtype) == (expected.shape, expected.dtype)
        assert mx.array_equal(part, expected)


def test_scales_keep_the_weight_dtype_so_activations_are_not_promoted():
    for method in METHODS:
        layer = _layer(method)
        assert [part.dtype for part in LowBitQuantizer.parts(layer)] == [mx.uint32, mx.bfloat16, mx.bfloat16]
        assert layer(mx.ones((1, IN), dtype=mx.bfloat16)).dtype == mx.bfloat16


def test_rotation_does_not_overflow_in_float16():
    x = mx.full((1, IN), 1000.0)
    signs = RotatedQuantizedLinear.default_signs()
    rotated = RotatedQuantizedLinear.rotate((x * mx.tile(signs, 2)).astype(mx.float16), signs)
    assert rotated.dtype == mx.float16
    assert rotated[0, 0].item() == 16000


# --- on-load quantization ---


def test_without_a_method_the_weights_are_what_nn_quantize_makes():
    weights = {"transformer": _tiny_weights(), "other": _tiny_weights()}
    models = _applied(weights, bits=3)
    for name, model in models.items():
        stock = Tiny()
        stock.update(weights[name])
        nn.quantize(stock, bits=3)
        assert type(model.wide) is nn.QuantizedLinear
        assert _same_parameters(model, stock)


@pytest.mark.parametrize(("method", "wide"), [("clip", nn.QuantizedLinear), ("rotate", RotatedQuantizedLinear)])
def test_a_method_touches_only_its_component_and_only_linears(method, wide):
    weights = {"transformer": _tiny_weights(), "other": _tiny_weights()}
    model, other = _applied(weights, bits=3, methods={"transformer": method}).values()
    stock, stock_other = _applied(weights, bits=3).values()
    assert type(model.wide) is wide
    # 128 inputs do not fill a rotation block, so this layer falls back to clip.
    assert type(model.narrow[0]) is nn.QuantizedLinear and model.narrow[0].quantize_method == "clip"
    assert not mx.array_equal(model.narrow[0].scales, stock.narrow[0].scales)
    assert _same_parameters(model.embed, stock.embed)
    # Outside the block list: 8 bits, as mx.quantize makes them. Without a method it has the bits of the run.
    assert type(model.head) is nn.QuantizedLinear and (model.head.bits, stock.head.bits) == (8, 3)
    assert not hasattr(model.head, "quantize_method")
    assert _same_parameters(other, stock_other)


def test_a_predicate_keeps_its_own_layout_under_a_method():
    model = Tiny()
    LowBitQuantizer.quantize(
        model,
        lambda path, module: {"bits": 8, "group_size": 32} if path == "blocks.0.narrow.0" else path == "blocks.0.wide",
        group_size=64,
        bits=3,
        method="rotate",
    )
    assert (model.wide.bits, model.wide.group_size) == (3, 64)
    assert (model.narrow[0].bits, model.narrow[0].group_size) == (8, 32)
    assert type(model.embed) is nn.Embedding


@pytest.mark.parametrize(("method", "bits"), [("rotate", None), ("hadamard", 3)])
def test_validate_refuses_a_method_it_cannot_apply(method, bits):
    with pytest.raises(ValueError, match="method"):
        LowBitQuantizer.validate(method, bits)
    with pytest.raises(ValueError, match="method"):
        Flux2Klein(quantize=bits, quantize_method=method)


# --- save and reload ---


def _saved(tmp_path, method: str) -> tuple[Tiny, dict]:
    models = _applied({"transformer": _tiny_weights(), "other": _tiny_weights()}, 3, {"transformer": method})
    ModelSaver.save_model(SimpleNamespace(**models), 3, str(tmp_path), TinyDefinition)
    index = json.loads((tmp_path / "transformer" / "model.safetensors.index.json").read_text())
    return models["transformer"], index["metadata"]


@pytest.mark.parametrize("method", METHODS)
def test_a_saved_model_reloads_to_the_same_layers_and_output(tmp_path, method):
    saved, _ = _saved(tmp_path, method)
    loaded = WeightLoader.load(TinyDefinition, model_path=str(tmp_path))
    assert loaded.meta_data.quantization_level == 3
    model = _applied(loaded.components, None, stored=3)["transformer"]
    assert type(model.wide) is type(saved.wide)
    assert _same_parameters(model, saved)
    x = mx.random.normal((2, IN))
    assert mx.array_equal(model(x), saved(x))
    assert SaveTarget.stored_quantization(str(tmp_path)) == 3


def test_an_mflux_that_does_not_know_the_rotation_stops_at_load(tmp_path):
    _, metadata = _saved(tmp_path, "rotate")
    # Older versions read the level with int(), and quote it when that fails.
    with pytest.raises(ValueError, match="newer mflux"):
        int(metadata["quantization_level"])
    _, shard = mx.load(str(next((tmp_path / "transformer").glob("*.safetensors"))), return_metadata=True)
    assert shard["quantization_level"] == metadata["quantization_level"]
    # Only the component with rotated layers says so, and a clip save is an ordinary q3 save.
    other = json.loads((tmp_path / "other" / "model.safetensors.index.json").read_text())
    assert other["metadata"]["quantization_level"] == "3"
    assert _saved(tmp_path / "clip", "clip")[1]["quantization_level"] == "3"


def test_a_rotated_file_never_loads_as_a_plain_layer():
    # Even with the level rewritten to "3": the keys fit no stock layer, so the forward pass cannot run.
    rotated = dict(tree_flatten(_layer("rotate").parameters()))
    assert rotated.keys() == {"weight", "rotated_scales", "rotated_biases", "hadamard_signs"}
    plain = nn.Linear(IN, OUT, bias=False)
    plain.update(rotated, strict=False)
    with pytest.raises(ValueError):
        plain(mx.ones((1, IN)))


@pytest.mark.parametrize("dropped", ["weight", "rotated_biases", "hadamard_signs"])
def test_an_incomplete_rotated_layer_is_refused(dropped):
    model = _applied({"transformer": _tiny_weights()}, 3, {"transformer": "rotate"})["transformer"]
    weights = model.parameters()
    block = weights["blocks"][0]
    block["wide"] = {k: v for k, v in block["wide"].items() if k != dropped}
    with pytest.raises(ValueError, match=f"wide in the checkpoint has no {dropped}"):
        _applied({"transformer": weights}, None, stored=3)


def test_a_rotated_layer_the_model_has_no_linear_for_is_refused():
    model = _applied({"transformer": _tiny_weights()}, 3, {"transformer": "rotate"})["transformer"]
    weights = model.parameters()
    weights["blocks"][0]["gone"] = weights["blocks"][0].pop("wide")
    with pytest.raises(ValueError, match="rotated layer at blocks.0.gone"):
        _applied({"transformer": weights}, None, stored=3)


@pytest.mark.parametrize("level", [None, "None", "3", 3])
def test_stored_level_reads_as_before(level):
    assert StoredQuantization.read(level) == (None if level in (None, "None") else 3)


# --- LoRA ---


def _adapter(base: nn.Module) -> LoRALinear:
    mx.random.seed(5)
    lora = LoRALinear.from_linear(base, r=4)
    lora.lora_A, lora.lora_B = mx.random.normal((IN, 4)) * 0.1, mx.random.normal((4, OUT)) * 0.1
    return lora


def _delta(lora: LoRALinear) -> mx.array:
    return (lora.scale * (lora.lora_A @ lora.lora_B)).T.astype(mx.float32)


@pytest.mark.parametrize("method", METHODS)
def test_a_runtime_adapter_adds_its_delta(method):
    base, x = _layer(method), mx.random.normal((2, IN))
    lora = _adapter(base)
    assert mx.allclose(lora(x) - base(x), x @ _delta(lora).T, atol=1e-3, rtol=1e-2)
    fused = FusedLoRALinear(base_linear=base, loras=[lora])
    assert mx.allclose(fused(x), lora(x), atol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_a_bake_with_the_source_quantizes_the_merged_weight_the_same_way(method):
    base = _layer(method)
    lora = _adapter(base)
    merged = _weight().astype(mx.float32) + _delta(lora)
    expected = LowBitQuantizer.quantize_linear(merged, None, method, group_size=GROUP, bits=3, dtype=mx.bfloat16)
    baked = LoRASaver._fold_before_quantizing(base, [lora], _weight())
    assert type(baked) is type(base) and baked.quantize_method == method
    assert _same_parameters(baked, expected)
    # Another weight is not this layer's source, so the fold does not use it.
    assert LoRASaver._fold_before_quantizing(base, [lora], _weight(seed=9)) is None


@pytest.mark.parametrize("bits", [3, 8])
@pytest.mark.parametrize("method", METHODS)
def test_a_bake_without_the_source_folds_into_the_decoded_weight(method, bits):
    base = _layer(method, bits)
    lora = _adapter(base)
    merged = _decoded(base) + _delta(lora)
    baked = LoRASaver._bake_lora_into_linear(base, lora)
    assert type(baked) is nn.QuantizedLinear and baked.bits == 8
    assert _error(merged, _decoded(baked)) < 0.02 * mx.linalg.norm(merged.reshape(-1)).item()


def test_lokr_and_dora_see_the_weight_in_the_input_basis():
    base, x = _layer("rotate"), mx.random.normal((2, IN))
    w1, w2 = mx.random.normal((8, 8)), mx.random.normal((OUT // 8, IN // 8)) * 0.01
    lokr = LoKrLinear.from_linear(base, w1, w2)
    assert mx.allclose(lokr(x) - base(x), x @ mx.kron(w1, w2).T, atol=1e-2, rtol=1e-2)
    plain = nn.Linear(IN, OUT, bias=False)
    plain.weight = _decoded(base)
    dora = mx.linalg.norm(plain.weight, axis=1, keepdims=True) * 1.1
    on_rotated, on_plain = (LoKrLinear.from_linear(layer, w1, w2, dora_scale=dora)(x) for layer in (base, plain))
    assert mx.allclose(on_rotated, on_plain, atol=2e-2, rtol=1e-2)


def test_training_injects_an_adapter_and_its_gradient_flows_through_the_rotation():
    model = SimpleNamespace(wide=_layer("rotate"))
    inject_lora_targets(model, [LoraTargetSpec(module_path="wide", rank=4)])
    assert isinstance(model.wide, LoRALinear)
    base, x = _layer("rotate"), mx.random.normal((3, IN))
    gradient = mx.grad(lambda value: (base(value) ** 2).sum())(x)
    dense = _decoded(base)
    assert mx.allclose(gradient, 2 * (x @ dense.T) @ dense, atol=2e-3, rtol=1e-2)


# --- FLUX.2, mflux-save and the command line ---


def _args(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["mflux-generate-flux2", "--prompt", "x", *argv])
    return flux2_generate.build_parser().parse_args()


def _sidecar(tmp_path, **metadata) -> str:
    path = tmp_path / "image.metadata.json"
    path.write_text(json.dumps({"mflux_version": "1", "model": "flux2-klein-4b", "seed": 1, "steps": 4} | metadata))
    return str(path)


def test_the_option_is_off_by_default_and_needs_a_bit_width(monkeypatch, capsys):
    assert _args(monkeypatch, "-q", "3").quantize_method is None
    assert _args(monkeypatch, "-q", "3", "--quantize-method", "rotate").quantize_method == "rotate"
    for quantize in ([], ["-q", "none"]):
        with pytest.raises(SystemExit):
            _args(monkeypatch, *quantize, "--quantize-method", "clip")
        assert "--quantize-method: needs a bit width" in capsys.readouterr().err


def test_a_sidecar_replays_the_method_unless_the_quantization_is_typed(monkeypatch, tmp_path):
    sidecar = _sidecar(tmp_path, quantize=3, quantize_method="rotate")
    args = _args(monkeypatch, "--config-from-metadata", sidecar)
    assert (args.quantize, args.quantize_method) == (3, "rotate")
    args = _args(monkeypatch, "--config-from-metadata", sidecar, "-q", "4")
    assert (args.quantize, args.quantize_method) == (4, None)
    args = _args(monkeypatch, "--config-from-metadata", sidecar, "--quantize-method", "clip")
    assert (args.quantize, args.quantize_method) == (3, "clip")


def test_a_method_loads_the_upstream_weights():
    config = AVAILABLE_MODELS["flux2-klein-4b"]
    root, reason, _ = PrequantizedResolution._resolve(
        config, None, 4, False, True, ["*"], ["transformer"], quantize_method="clip"
    )
    assert root == config.model_name and "--quantize-method" in reason


@pytest.mark.parametrize("stored", [None, 3])
def test_flux2_applies_the_method_to_the_transformer_and_records_it(monkeypatch, capsys, stored):
    source = {"transformer": _tiny_weights(), "text_encoder": _tiny_weights(), "vae": _tiny_weights()}
    if stored is not None:
        source = {name: _applied({"other": weights}, 3)["other"].parameters() for name, weights in source.items()}
    loaded = LoadedWeights(components=source, meta_data=MetaData(quantization_level=stored))

    def init_models(model):
        model.transformer, model.text_encoder, model.vae = Tiny(), Tiny(), Tiny()

    monkeypatch.setattr(Flux2Initializer, "_load_weights", staticmethod(lambda path: loaded))
    monkeypatch.setattr(Flux2Initializer, "_init_tokenizers", staticmethod(lambda model, path: None))
    monkeypatch.setattr(Flux2Initializer, "_init_models", staticmethod(init_models))
    model = Flux2Klein(quantize=3, quantize_method="rotate")
    assert type(model.text_encoder.wide) is type(model.vae.wide) is nn.QuantizedLinear
    if stored is None:
        assert type(model.transformer.wide) is RotatedQuantizedLinear
        assert model._generation_parameters()["quantize_method"] == "rotate"
    else:
        assert type(model.transformer.wide) is nn.QuantizedLinear
        assert "quantize_method" not in model._generation_parameters()
        assert "Ignoring the quantize method 'rotate'" in capsys.readouterr().out


def test_mflux_save_names_the_method(monkeypatch, tmp_path):
    monkeypatch.setenv("MFLUX_MODELS_DIR", str(tmp_path))
    assert SaveTarget.resolve(None, "z-image-turbo", None, 3, False).name == "Z-Image-Turbo-mflux-q3"
    named = SaveTarget.resolve(None, "flux2-klein-4b", None, 3, False, quantize_method="rotate").name
    assert named.endswith("-mflux-q3-rotate")
    assert SaveTarget.OLD_SUFFIX.sub("", named) == named.removesuffix("-mflux-q3-rotate")


# --- every command that has -q ---


@pytest.mark.parametrize("method", METHODS)
def test_the_command_method_reaches_a_model_without_the_argument(monkeypatch, method):
    weights = {"transformer": _tiny_weights(), "other": _tiny_weights()}
    monkeypatch.setattr(LowBitQuantizer, "cli_method", method)
    models = _applied(weights, 3)
    assert _same_parameters(models["transformer"], _applied(weights, 3, {"transformer": method})["transformer"])
    monkeypatch.setattr(LowBitQuantizer, "cli_method", None)
    assert _same_parameters(models["other"], _applied(weights, 3)["other"])
    assert not _same_parameters(models["transformer"], _applied(weights, 3)["transformer"])


def test_the_command_method_is_for_the_denoiser_components():
    names = ("transformer", "unet", "controlnet", "transformer_controlnet", "unconditional_transformer")
    assert all(LowBitQuantizer.is_denoiser(name) for name in names)
    assert not any(LowBitQuantizer.is_denoiser(name) for name in ("text_encoder", "t5_encoder", "vae", "decoder"))


def test_stored_quantized_weights_ignore_the_command_method(monkeypatch, capsys):
    stored = _applied({"transformer": _tiny_weights()}, 3)["transformer"].parameters()
    monkeypatch.setattr(LowBitQuantizer, "cli_method", "clip")
    models = _applied({"transformer": stored}, None, stored=3)
    assert "Ignoring the quantize method 'clip'" in capsys.readouterr().out
    assert LowBitQuantizer.cli_method is None
    assert not hasattr(models["transformer"].wide, "quantize_method")


def test_every_command_with_q_takes_the_option_and_the_loader_gets_it(monkeypatch):
    from mflux.models.z_image.cli import z_image_generate

    argv = ["mflux-generate-z-image", "--prompt", "x", "-q", "3"]
    monkeypatch.setattr(sys, "argv", [*argv, "--quantize-method", "clip"])
    assert z_image_generate.build_parser().parse_args().quantize_method == "clip"
    assert LowBitQuantizer.cli_method == "clip"
    config = AVAILABLE_MODELS["flux2-klein-4b"]
    root, reason, _ = PrequantizedResolution._resolve(config, None, 4, False, True, ["*"], ["transformer"])
    assert root == config.model_name and "--quantize-method" in reason
    monkeypatch.setattr(sys, "argv", argv)
    z_image_generate.build_parser().parse_args()
    assert LowBitQuantizer.cli_method is None


def test_a_generation_runs_the_search_of_a_model_that_nobody_evaluated_after_its_callbacks(monkeypatch):
    from mflux.callbacks.callback_registry import CallbackRegistry

    # --low-ram drops the text encoder in a before-loop callback: the search must not share memory with it.
    evaluated, registry = [], CallbackRegistry()
    registry.register(SimpleNamespace(call_before_loop=lambda **_: evaluated.append("callback")))
    real = LowBitQuantizer.evaluate
    monkeypatch.setattr(LowBitQuantizer, "evaluate", staticmethod(lambda m: (evaluated.append(m), real(m, False))))
    lazy, by_its_loader = (_applied({"transformer": _tiny_weights()}, 3, {"transformer": "clip"}) for _ in range(2))
    real(by_its_loader["transformer"], False)
    registry.start(seed=1, prompt="x", config=None).before_loop(mx.zeros(1))
    assert evaluated == ["callback", lazy["transformer"]]
    registry.start(seed=1, prompt="x", config=None).before_loop(mx.zeros(1))
    assert evaluated == ["callback", lazy["transformer"], "callback"]


def test_a_save_runs_the_search_that_no_generation_ran(tmp_path, monkeypatch):
    monkeypatch.setattr(LowBitQuantizer, "cli_method", "clip")
    models = _applied({"transformer": _tiny_weights(), "other": _tiny_weights()}, 3)
    assert [reference() for reference in LowBitQuantizer._pending] == [models["transformer"]]
    ModelSaver.save_model(SimpleNamespace(**models), 3, str(tmp_path), TinyDefinition)
    assert not LowBitQuantizer._pending


def _applied_single(model: nn.Module, weights: dict, stored: int | None) -> None:
    loaded = LoadedWeights(components={"controlnet": weights}, meta_data=MetaData(quantization_level=stored))
    component = ComponentDefinition(name="controlnet", hf_subdir="controlnet", mapping_getter=None)
    WeightApplier.apply_and_quantize_single(loaded, model, component, None)


def test_a_rotated_layer_that_two_components_share_is_restored_once():
    # The Z-Image ControlNet holds the refiners of the transformer, and its file holds their rotated weights too.
    stored = _applied({"transformer": _tiny_weights()}, 3, {"transformer": "rotate"})["transformer"].parameters()
    transformer = _applied({"transformer": stored}, None, stored=3)["transformer"]
    controlnet = Tiny()
    controlnet.blocks = transformer.blocks
    _applied_single(controlnet, stored, 3)
    assert controlnet.wide is transformer.wide and isinstance(controlnet.wide, RotatedQuantizedLinear)
    assert isinstance(controlnet.head, nn.QuantizedLinear)
    x = mx.random.normal((2, IN))
    assert mx.array_equal(controlnet(x), transformer(x))


def test_the_loader_of_one_component_ignores_the_command_method_on_stored_weights(monkeypatch, capsys):
    stored = _applied({"transformer": _tiny_weights()}, 3)["transformer"].parameters()
    monkeypatch.setattr(LowBitQuantizer, "cli_method", "clip")
    _applied_single(Tiny(), stored, 3)
    assert "Ignoring the quantize method 'clip'" in capsys.readouterr().out
    assert LowBitQuantizer.cli_method is None


@pytest.mark.parametrize("method", METHODS)
def test_an_fp8_layer_gets_the_method_as_a_linear_does(method):
    from mflux.models.common.lora.layer.dense_weight import dense_weight
    from mflux.models.ideogram4.model.ideogram4_transformer.fp8_linear import Fp8Linear

    layer = Fp8Linear(IN, OUT, bias=False)
    layer.weight, layer.weight_scale = mx.to_fp8(_weight(dtype=mx.float32) * 8), mx.full((OUT,), 0.125)
    real, stock = dense_weight(layer), layer.to_quantized(group_size=GROUP, bits=3)
    quantized = LowBitQuantizer.quantize_layer(layer, method, GROUP, 3)
    assert isinstance(quantized, RotatedQuantizedLinear) == (method == "rotate")
    assert LowBitQuantizer.parts(quantized)[1].dtype == layer.compute_dtype
    assert _error(real, _decoded(quantized)) < _error(real, _decoded(stock))


def test_krea2_reads_the_shape_of_a_rotated_layer():
    from mflux.models.krea2.krea2_initializer import Krea2Initializer

    assert Krea2Initializer._weight_shape(_layer("rotate")) == (OUT, IN)


def test_without_a_predicate_every_layer_that_can_be_quantized_is():
    model = Tiny()
    LowBitQuantizer.quantize(model, None, GROUP, 3, "clip")
    assert model.wide.quantize_method == "clip" and isinstance(model.embed, nn.QuantizedEmbedding)
