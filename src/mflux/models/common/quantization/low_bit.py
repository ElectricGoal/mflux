import weakref
from itertools import product
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map_with_path
from tqdm import tqdm

from mflux.models.common.quantization.low_bit_search_kernel import LowBitSearchKernel

if TYPE_CHECKING:
    from mflux.models.common.weights.loading.loaded_weights import LoadedWeights


class RotatedQuantizedLinear(nn.Module):
    # Holds the quantized form of W R^T and multiplies it by R x, so the rotation cancels: W x = (W R^T)(R x).
    # R flips signs, then applies an orthonormal Hadamard transform to each block of 256 inputs. It spreads an
    # outlier over its block, so one large weight no longer sets the step of a whole quantization group.
    #
    # Not an nn.QuantizedLinear, and no "scales" parameter, on purpose. Code that decodes a quantized layer would
    # get the rotated weight and not know it, and a loader that does not know this layer would build a plain
    # quantized one from its tensors and generate noise. Without "scales" it finds a packed weight that fits no layer.
    BLOCK = 256
    quantize_method = "rotate"

    def __init__(
        self,
        weight: mx.array,
        rotated_scales: mx.array,
        rotated_biases: mx.array,
        hadamard_signs: mx.array,
        group_size: int,
        bits: int,
        bias: mx.array | None = None,
    ):
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.weight = weight
        self.rotated_scales = rotated_scales
        self.rotated_biases = rotated_biases
        # The sign of each input in a block, saved with the layer so that the file says how to decode it.
        self.hadamard_signs = hadamard_signs
        if bias is not None:
            self.bias = bias
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.quantized_matmul(
            RotatedQuantizedLinear.rotate(x, self.hadamard_signs),
            self.weight,
            scales=self.rotated_scales,
            biases=self.rotated_biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        return y + self.bias if "bias" in self else y

    def dense_weight(self, dtype: mx.Dtype | None = None) -> mx.array:
        # The weight in the input basis, as an adapter or a merge needs it. The scales are cast first: with
        # dtype=float32 mx.dequantize still multiplies in their own dtype.
        rotated = mx.dequantize(
            self.weight,
            self.rotated_scales.astype(mx.float32),
            self.rotated_biases.astype(mx.float32),
            group_size=self.group_size,
            bits=self.bits,
        )
        blocks = mx.hadamard_transform(rotated.reshape(rotated.shape[0], -1, self.hadamard_signs.size))
        return (blocks * self.hadamard_signs).reshape(rotated.shape).astype(dtype or self.rotated_scales.dtype)

    @staticmethod
    def rotate(x: mx.array, signs: mx.array) -> mx.array:
        # The Metal kernel scales by 1/16 after it has summed the block, so float16 overflows from about |x| = 256.
        wide = x.astype(mx.float32) if x.dtype == mx.float16 else x
        blocks = wide.reshape(*x.shape[:-1], -1, signs.size) * signs.astype(wide.dtype)
        return mx.hadamard_transform(blocks).reshape(x.shape).astype(x.dtype)

    @staticmethod
    def default_signs() -> mx.array:
        # The Rudin-Shapiro sequence: it turns every Walsh function, a constant block included, into a flat block.
        # A fixed sequence, so that a layer does not depend on a random generator.
        index = np.arange(RotatedQuantizedLinear.BLOCK, dtype=np.uint8)
        pairs = np.unpackbits((index & (index >> 1))[:, None], axis=1).sum(axis=1)
        return mx.array(np.where(pairs % 2, -1, 1).astype(np.int8))


class LowBitQuantizer:
    # Better weights at the same bit width than mx.quantize, which fits each group's grid to its minimum and maximum.
    # clip searches the grid with the smallest squared error; the layer stays an nn.QuantizedLinear.
    # rotate does the same on the rotated weight, for every Linear whose input width is a multiple of 256.
    METHODS = ("clip", "rotate")

    # The --quantize-method of this command. The parser sets it. The shared loader reads it for a model class that has
    # no quantize_method argument, so the option works on every command that has -q.
    # shortcut: one value for the process, like the -q request in PrequantizedResolution; give a model class its own
    # quantize_method argument when the Python API needs the method for it.
    cli_method: str | None = None
    # The models whose layers quantize() left lazy and that evaluate() has not seen yet.
    _pending: list[weakref.ref] = []

    # Each start clips the minimum and the maximum of a group to these shares, independently.
    _STARTS = tuple(product((1.0, 0.85, 0.7, 0.55), repeat=2))
    _REFINE_STEPS = 3
    _CHUNK_ELEMENTS = 1 << 22
    _READ_AHEAD = 4
    PROTECTED_BITS = 8

    @staticmethod
    def feeds_every_block(path: str) -> bool:
        # A layer outside the block lists: an embedder, the shared modulation, the output head. It runs once and every
        # block depends on it, so its error is not averaged over the depth of the model. On FLUX.2 klein 4B at 3 bits,
        # 8 bits for these layers cost 7% more memory and lower the output error as much as the rotation does.
        # A list index at the end of a path is a layer of an nn.Sequential (the shared modulation of Qwen-Image-2.1), and
        # not a block.
        # shortcut: a model that keeps its blocks outside lists would get 8 bits everywhere, give it its own rule then.
        return not any(part.isdigit() for part in path.split(".")[:-1])

    @staticmethod
    def validate(method: str | None, bits: int | None) -> None:
        if method is None:
            return
        if method not in LowBitQuantizer.METHODS:
            raise ValueError(f"Unknown quantize method {method!r}; supported: {', '.join(LowBitQuantizer.METHODS)}.")
        if bits is None:
            raise ValueError(f"The quantize method {method!r} needs a bit width (-q 3, 4, 5, 6 or 8; quantize=N).")

    @staticmethod
    def applicable(method: str | None, weights: "LoadedWeights") -> str | None:
        # The method to use for a loaded checkpoint: none when its weights are already quantized.
        if method is None:
            return None
        stored_bits = weights.meta_data.quantization_level
        if stored_bits is not None:
            print(f"⚠️  Model is pre-quantized at {stored_bits}-bit. Ignoring the quantize method {method!r}.")
            # Ignored for the whole command: the loader does not warn again, and the image does not record it.
            LowBitQuantizer.cli_method = None
            return None
        return method

    @staticmethod
    def is_denoiser(component: str) -> bool:
        # The components that cli_method applies to. Text encoders and VAEs keep nn.quantize.
        return "transformer" in component or component in ("unet", "controlnet")

    @staticmethod
    def cli_methods(components, weights: "LoadedWeights") -> dict[str, str]:
        denoisers = [name for name in components if LowBitQuantizer.is_denoiser(name)]
        method = LowBitQuantizer.applicable(LowBitQuantizer.cli_method, weights) if denoisers else None
        return {} if method is None else dict.fromkeys(denoisers, method)

    @staticmethod
    def generation_parameters(model) -> dict:
        # The method changes the image, so a run that used one records it and --config-from-metadata replays it.
        method = getattr(model, "quantize_method", None)
        return {} if method is None else {"quantize_method": method}

    @staticmethod
    def quantize(model: nn.Module, class_predicate, group_size: int, bits: int, method: str) -> None:
        # nn.quantize with a method. As lazy as nn.quantize: call evaluate() once nothing else holds the weights.
        def convert(path: str, module: nn.Module) -> nn.Module:
            chosen = class_predicate(path, module) if class_predicate else hasattr(module, "to_quantized")
            if not chosen:
                return module
            layout = {"group_size": group_size, "bits": bits} | (chosen if isinstance(chosen, dict) else {})
            if LowBitQuantizer.feeds_every_block(path):
                layout["bits"] = max(layout["bits"], LowBitQuantizer.PROTECTED_BITS)
                return module.to_quantized(**layout)
            return LowBitQuantizer.quantize_layer(module, method=method, **layout)

        leaves = tree_map_with_path(convert, model.leaf_modules(), is_leaf=nn.Module.is_module)
        model.update_modules(leaves)
        LowBitQuantizer._pending.append(weakref.ref(model))

    @staticmethod
    def quantize_layer(layer: nn.Module, method: str, group_size: int, bits: int) -> nn.Module:
        from mflux.models.common.lora.layer.dense_weight import dense_weight, is_fp8_linear

        # An fp8 layer (Ideogram 4) holds codes and a scale for each row: its real weight is quantized, in its own dtype.
        fp8 = is_fp8_linear(layer)
        if fp8 or type(layer) is nn.Linear:
            dtype = layer.compute_dtype if fp8 else layer.weight.dtype
            return LowBitQuantizer.quantize_linear(
                dense_weight(layer), layer.get("bias"), method, group_size=group_size, bits=bits, dtype=dtype
            )
        # Any other layer that nn.quantize accepts, an embedding for example, stays as mx.quantize makes it.
        return layer.to_quantized(group_size=group_size, bits=bits)

    @staticmethod
    def quantize_linear(
        weight: mx.array, bias: mx.array | None, method: str, group_size: int, bits: int, dtype: mx.Dtype
    ) -> nn.QuantizedLinear | RotatedQuantizedLinear:
        # dtype is the one the scales and biases get: float32 ones would promote every activation.
        outputs, inputs = weight.shape
        if method == "rotate" and inputs % RotatedQuantizedLinear.BLOCK == 0:
            signs = RotatedQuantizedLinear.default_signs()
            rotated = RotatedQuantizedLinear.rotate(weight.astype(mx.float32), signs)
            codes, scales, biases = LowBitQuantizer.search(rotated, group_size, bits, dtype)
            return RotatedQuantizedLinear(codes, scales, biases, signs, group_size=group_size, bits=bits, bias=bias)
        layer = nn.QuantizedLinear(inputs, outputs, bias=False, group_size=group_size, bits=bits)
        layer.weight, layer.scales, layer.biases = LowBitQuantizer.search(weight, group_size, bits, dtype)
        if bias is not None:
            layer.bias = bias
        # Not a parameter, so it is not saved: a bake reads it to quantize the merged weight the same way.
        layer.quantize_method = "clip"
        return layer

    @staticmethod
    def parts(layer: nn.QuantizedLinear | RotatedQuantizedLinear) -> tuple[mx.array, mx.array, mx.array | None]:
        # The packed codes, scales and biases, whatever the layer calls them.
        if isinstance(layer, RotatedQuantizedLinear):
            return layer.weight, layer.rotated_scales, layer.rotated_biases
        return layer.weight, layer.scales, getattr(layer, "biases", None)

    @staticmethod
    def evaluate(model: nn.Module, progress: bool = True) -> None:
        # Quantizes one layer at a time, so that the source weights of a few layers only are in memory. The next layers
        # are read while the GPU works. Without this, a compiled denoiser would hold the whole lazy graph and run it
        # again on every step.
        pending = [reference() for reference in LowBitQuantizer._pending]
        LowBitQuantizer._pending = [weakref.ref(m) for m in pending if m is not None and m is not model]
        layers = [layer.parameters() for _, layer in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)]
        for index, parameters in enumerate(tqdm(layers, desc="Quantizing", unit="layer", disable=not progress)):
            mx.async_eval(layers[index + 1 : index + 1 + LowBitQuantizer._READ_AHEAD])
            mx.eval(parameters)
        mx.clear_cache()

    @staticmethod
    def evaluate_pending() -> None:
        # Every generation calls this before its loop (GenerationContext.before_loop), and so does a save. A model whose
        # loader did not call evaluate() gets it before the first step, from the command line and from Python.
        for reference in LowBitQuantizer._pending[:]:
            if (model := reference()) is not None:
                LowBitQuantizer.evaluate(model)
        LowBitQuantizer._pending.clear()

    @staticmethod
    def search(weight: mx.array, group_size: int, bits: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
        # The packed codes, scales and biases of mx.quantize, with scales and biases in dtype.
        if LowBitSearchKernel.supports(group_size):
            return LowBitSearchKernel.search(weight, group_size, bits, dtype)
        rows = max(1, LowBitQuantizer._CHUNK_ELEMENTS // weight.shape[1])
        parts = []
        for start in range(0, weight.shape[0], rows):
            chunk = weight[start : start + rows].astype(mx.float32)
            _, scales, biases = mx.quantize(chunk, group_size=group_size, bits=bits)
            steps, edges, scales, biases = LowBitQuantizer._search_groups(
                chunk, scales.astype(dtype), biases.astype(dtype), group_size, bits
            )
            codes = LowBitQuantizer.affine_codes(chunk, steps, edges, group_size=group_size, bits=bits)
            parts.append((codes, scales, biases))
        weight, scales, biases = (mx.concatenate(part) for part in zip(*parts))
        return weight, scales, biases

    @staticmethod
    def affine_codes(weight: mx.array, scales: mx.array, biases: mx.array, group_size: int, bits: int) -> mx.array:
        # The affine codes of `weight` rounded against the given scales and biases, packed as
        # mx.quantize packs them: one bitstream per row, lowest bits first.
        rows, cols = weight.shape
        groups = weight.astype(mx.float32).reshape(rows, cols // group_size, group_size)
        steps = scales.astype(mx.float32)[..., None]
        edges = biases.astype(mx.float32)[..., None]
        codes = mx.clip(mx.round((groups - edges) / steps), 0, (1 << bits) - 1)
        if 32 % bits == 0:
            # 2, 4 and 8 bits: whole codes per 32-bit word.
            per_word = 32 // bits
            words = codes.astype(mx.uint32).reshape(rows, cols // per_word, per_word)
            shifts = (mx.arange(per_word, dtype=mx.uint32) * bits)[None, None, :]
            return mx.sum(mx.left_shift(words, shifts), axis=-1)
        # 3, 5 and 6 bits: eight codes fill exactly `bits` bytes, so they are joined in a uint64
        # and its low bytes kept.
        joined = codes.astype(mx.uint64).reshape(rows, cols // 8, 8)
        shifts = (mx.arange(8, dtype=mx.uint64) * bits)[None, None, :]
        joined = mx.sum(mx.left_shift(joined, shifts), axis=-1)
        packed = joined.view(mx.uint8).reshape(rows, cols // 8, 8)[:, :, :bits]
        return packed.reshape(rows, cols * bits // 8).view(mx.uint32)

    @staticmethod
    @mx.compile
    def _search_groups(
        weight: mx.array, scales: mx.array, biases: mx.array, group_size: int, bits: int
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        # The reference that LowBitSearchKernel reproduces bit for bit, and the path for a machine without Metal.
        # Two grids for each group: the scales and biases to round to, then those to store and decode with.
        # scales and biases come from mx.quantize and stay for a group that the search does not improve.
        levels = (1 << bits) - 1
        groups = weight.reshape(*scales.shape, group_size)
        mean = groups.mean(axis=-1, keepdims=True)
        centered = groups - mean
        low, high = centered.min(axis=-1, keepdims=True), centered.max(axis=-1, keepdims=True)

        def codes(scale, bias):
            return mx.clip(mx.round((groups - bias) / mx.where(scale == 0, 1, scale)), 0, levels)

        def moments(q):
            q_mean = q.mean(axis=-1, keepdims=True)
            variance = (q * q).sum(axis=-1, keepdims=True) - group_size * q_mean * q_mean
            return q_mean, variance, (q * centered).sum(axis=-1, keepdims=True)

        def refit(scale, bias):
            # Round to the grid, then the least-squares scale and bias for those codes. The first value is the
            # squared error of the fit, less a constant of the group.
            q_mean, variance, covariance = moments(codes(scale, bias))
            scale = covariance / mx.where(variance == 0, 1, variance)
            return -scale * covariance, scale, mean - scale * q_mean

        def better(new, old):
            wins = new[0] < old[0]
            return tuple(mx.where(wins, n, o) for n, o in zip(new, old))

        fits = [refit((high * b - low * a) / levels, mean + low * a) for a, b in LowBitQuantizer._STARTS]
        best = fits[0]
        for fit in fits[1:]:
            best = better(fit, best)
        for _ in range(LowBitQuantizer._REFINE_STEPS):
            best = better(refit(best[1], best[2]), best)

        # A least-squares fit shrinks: at 3 bits every layer would answer about 3% too low, and that adds up over the
        # depth of the model, where noise partly cancels. So store the scale that keeps <decoded, weight> at |weight|^2.
        _, step, edge = best
        q = codes(step, edge)
        q_mean, _, covariance = moments(q)
        scale = (centered * centered).sum(axis=-1, keepdims=True) / mx.where(covariance == 0, 1, covariance)
        bias = mean - scale * q_mean

        def error(q, scale, bias):
            # What the stored layer decodes to: scale and bias in their own dtype.
            return ((q * scale.astype(mx.float32) + bias.astype(mx.float32) - groups) ** 2).sum(axis=-1, keepdims=True)

        stock = scales[..., None], biases[..., None]
        found = scale.astype(scales.dtype), bias.astype(biases.dtype)
        wins = (error(q, *found) < error(codes(*(part.astype(mx.float32) for part in stock)), *stock)) & (step != 0)
        grids = (step, stock[0]), (edge, stock[1]), (found[0], stock[0]), (found[1], stock[1])
        return tuple(mx.where(wins, new, old)[..., 0] for new, old in grids)


class StoredQuantization:
    # The quantization_level of a saved component: the bit width, plus a note when it holds rotated layers. An mflux
    # that does not know them reads the level with int(), so it stops at load and its error quotes the note.
    ROTATED_NOTE = " (rotated weights: load this model with a newer mflux)"

    @staticmethod
    def write(bits: int | None, model: nn.Module) -> str:
        rotated = any(isinstance(module, RotatedQuantizedLinear) for module in model.modules())
        return f"{bits}{StoredQuantization.ROTATED_NOTE if rotated else ''}"

    @staticmethod
    def read(level: object) -> int | None:
        # Raises ValueError or TypeError for a level that is not a bit width.
        if level in (None, "None", "null", ""):
            return None
        return int(level.removesuffix(StoredQuantization.ROTATED_NOTE) if isinstance(level, str) else level)
