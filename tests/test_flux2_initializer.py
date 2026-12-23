from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config import ModelConfig
from mflux.models.common.quantization.low_bit import LowBitQuantizer
from mflux.models.flux2.flux2_initializer import Flux2Initializer
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder


def _encoder(**options) -> Qwen3TextEncoder:
    mx.random.seed(0)
    return Qwen3TextEncoder(
        vocab_size=8,
        hidden_size=8,
        num_hidden_layers=30,
        num_attention_heads=1,
        num_key_value_heads=1,
        intermediate_size=8,
        head_dim=8,
        **options,
    )


def _model(bits: int | None) -> SimpleNamespace:
    return SimpleNamespace(bits=bits, quantize_method=None, text_encoder=_encoder(), transformer=nn.Linear(4, 4))


def _first(parameters: dict) -> int:
    return id(tree_flatten(parameters)[0][1])


def _tokenizers(done_after: int) -> SimpleNamespace:
    # A future that is done after so many questions.
    answers = iter([False] * done_after)
    return SimpleNamespace(done=lambda: next(answers, True))


@pytest.fixture
def evaluated(monkeypatch):
    # The ids of what the initializer reads: the transformer as a module, encoder layers by their first array.
    seen = []
    monkeypatch.setattr(LowBitQuantizer, "evaluate", staticmethod(lambda model, progress=True: seen.append(id(model))))
    monkeypatch.setattr(mx, "eval", lambda parameters: seen.append(_first(parameters)))
    return seen


@pytest.mark.fast
@pytest.mark.parametrize("quantized_on_load", [False, True])
def test_only_weights_that_are_quantized_on_load_are_read_early(evaluated, quantized_on_load):
    model = _model(bits=4)
    Flux2Initializer._evaluate(model, quantized_on_load, _tokenizers(done_after=0))
    assert evaluated == ([id(model.transformer)] if quantized_on_load else [])


@pytest.mark.fast
def test_the_encoder_is_read_while_the_tokenizers_load(evaluated):
    model = _model(bits=4)
    encoder = model.text_encoder
    Flux2Initializer._evaluate(model, False, _tokenizers(done_after=3))
    assert evaluated == [_first(m.parameters()) for m in (encoder.embed_tokens, *encoder.layers[:2])]

    evaluated.clear()
    Flux2Initializer._evaluate(model, False, _tokenizers(done_after=99))
    assert evaluated == [_first(m.parameters()) for m in (encoder.embed_tokens, *encoder.layers[:27])]


@pytest.mark.fast
def test_unquantized_weights_stay_lazy(evaluated):
    Flux2Initializer._evaluate(_model(bits=None), False, _tokenizers(done_after=99))
    assert evaluated == []


@pytest.mark.fast
def test_a_tokenizer_error_reaches_the_caller(monkeypatch):
    def fail(model, path):
        raise ValueError("broken tokenizer")

    for step in ("_load_weights", "_init_models", "_apply_weights", "_apply_lora"):
        monkeypatch.setattr(Flux2Initializer, step, staticmethod(lambda *a: None))
    monkeypatch.setattr(Flux2Initializer, "_init_tokenizers", staticmethod(fail))
    with pytest.raises(ValueError, match="broken tokenizer"):
        Flux2Initializer.init(SimpleNamespace(bits=None), ModelConfig.flux2_klein_4b(), quantize=None)


@pytest.mark.fast
def test_an_encoder_that_evaluates_its_layers_gives_the_same_embedding():
    tokens = mx.array([[1, 2, 3, 0]])
    mask = mx.array([[1, 1, 1, 0]])
    whole, by_layer = _encoder(), _encoder(evaluate_layers=True)
    assert mx.array_equal(by_layer.get_prompt_embeds(tokens, mask), whole.get_prompt_embeds(tokens, mask))
