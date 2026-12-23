from functools import cache

import mlx.core as mx


class LowBitSearchKernel:
    # The range search of LowBitQuantizer as one Metal kernel: each thread fits one group and packs its codes, so a
    # layer needs one pass instead of a graph that keeps 20 candidate grids of every weight in memory.
    #
    # It gives the same bits as LowBitQuantizer._search_groups, not only close ones. For that it does the same float32
    # operations in the same order, and FP_CONTRACT stays off: a fused multiply-add rounds once where MLX rounds twice.
    _HEADER = """
struct Fit {
    float error, step, edge;

    // The least-squares scale and bias of the codes that these sums describe.
    static Fit of(float sum, float squares, float products, float mean, float group) {
        #pragma STDC FP_CONTRACT OFF
        const float q_mean = sum * (1.0f / group);
        const float variance = squares - group * q_mean * q_mean;
        const float step = products / (variance == 0.0f ? 1.0f : variance);
        return {-step * products, step, mean - step * q_mean};
    }
};
"""
    _SOURCE = """
    #pragma STDC FP_CONTRACT OFF
    constexpr float levels = float((1 << BITS) - 1);
    constexpr int words = GROUP * BITS / 32;
    const uint group = thread_position_in_grid.x;
    const device auto* w = weight + size_t(group) * GROUP;

    float total = 0.0f, low = INFINITY, high = -INFINITY;
    for (int i = 0; i < GROUP; i++) total += float(w[i]);
    const float mean = total * (1.0f / GROUP);
    for (int i = 0; i < GROUP; i++) {
        low = min(low, float(w[i]) - mean);
        high = max(high, float(w[i]) - mean);
    }

    // LowBitQuantizer._STARTS: row k clips the minimum to clips[k], and lane j the maximum to clips[j].
    const float4 clips = float4(1.0f, 0.85f, 0.7f, 0.55f);
    float4 steps[4], edges[4], sums[4], squares[4], products[4];
    for (int k = 0; k < 4; k++) {
        steps[k] = (high * clips - low * clips[k]) / levels;
        steps[k] = select(steps[k], float4(1.0f), steps[k] == 0.0f);
        edges[k] = mean + low * clips[k];
        sums[k] = squares[k] = products[k] = 0.0f;
    }
    for (int i = 0; i < GROUP; i++) {
        const float x = w[i];
        for (int k = 0; k < 4; k++) {
            const float4 q = clamp(rint((x - edges[k]) / steps[k]), 0.0f, levels);
            sums[k] += q;
            squares[k] += q * q;
            products[k] += q * (x - mean);
        }
    }
    Fit best = Fit::of(sums[0][0], squares[0][0], products[0][0], mean, GROUP);
    for (int k = 1; k < 16; k++) {
        const Fit fit = Fit::of(sums[k / 4][k % 4], squares[k / 4][k % 4], products[k / 4][k % 4], mean, GROUP);
        if (fit.error < best.error) best = fit;
    }

    // LowBitQuantizer._REFINE_STEPS, then one more pass for the sums of the final codes.
    float sum, product, divisor;
    for (int round = 0; round <= 3; round++) {
        float square = 0.0f;
        sum = product = 0.0f;
        divisor = best.step == 0.0f ? 1.0f : best.step;
        for (int i = 0; i < GROUP; i++) {
            const float x = w[i];
            const float q = clamp(rint((x - best.edge) / divisor), 0.0f, levels);
            sum += q;
            square += q * q;
            product += q * (x - mean);
        }
        if (round == 3) break;
        const Fit fit = Fit::of(sum, square, product, mean, GROUP);
        if (fit.error < best.error) best = fit;
    }

    float energy = 0.0f;
    for (int i = 0; i < GROUP; i++) energy += (float(w[i]) - mean) * (float(w[i]) - mean);
    const float exact = energy / (product == 0.0f ? 1.0f : product);
    const T scale = T(exact), bias = T(mean - exact * (sum * (1.0f / GROUP)));

    const float stock_scale = float(scales[group]), stock_bias = float(biases[group]);
    const float stock_divisor = stock_scale == 0.0f ? 1.0f : stock_scale;
    float error = 0.0f, stock_error = 0.0f;
    for (int i = 0; i < GROUP; i++) {
        const float x = w[i];
        const float q = clamp(rint((x - best.edge) / divisor), 0.0f, levels);
        const float stock_q = clamp(rint((x - stock_bias) / stock_divisor), 0.0f, levels);
        const float miss = q * float(scale) + float(bias) - x;
        const float stock_miss = stock_q * stock_scale + stock_bias - x;
        error += miss * miss;
        stock_error += stock_miss * stock_miss;
    }
    const bool wins = error < stock_error && best.step != 0.0f;
    found_scales[group] = wins ? scale : scales[group];
    found_biases[group] = wins ? bias : biases[group];

    const float step = wins ? best.step : stock_scale, edge = wins ? best.edge : stock_bias;
    uint packed[words] = {0};
    for (int i = 0; i < GROUP; i++) {
        const uint code = uint(clamp(rint((float(w[i]) - edge) / step), 0.0f, levels));
        const int word = i * BITS / 32, shift = i * BITS % 32;
        packed[word] |= code << shift;
        if (shift + BITS > 32) packed[word + 1] |= code >> (32 - shift);
    }
    for (int i = 0; i < words; i++) codes[size_t(group) * words + i] = packed[i];
"""

    @staticmethod
    def supports(group_size: int) -> bool:
        # mx.sum adds up to 64 values one after the other, as the kernel does, and more than 64 in another order.
        return group_size <= 64 and mx.metal.is_available() and mx.default_device() == mx.gpu

    @staticmethod
    def search(weight: mx.array, group_size: int, bits: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
        rows, columns = weight.shape
        _, scales, biases = mx.quantize(weight.astype(mx.float32), group_size=group_size, bits=bits)
        codes, scales, biases = LowBitSearchKernel._kernel()(
            inputs=[weight, scales.astype(dtype), biases.astype(dtype)],
            template=[("T", dtype), ("GROUP", group_size), ("BITS", bits)],
            grid=(rows * columns // group_size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, columns * bits // 32), scales.shape, biases.shape],
            output_dtypes=[mx.uint32, dtype, dtype],
        )
        return codes, scales, biases

    @staticmethod
    @cache
    def _kernel():
        return mx.fast.metal_kernel(
            name="low_bit_search",
            input_names=["weight", "scales", "biases"],
            output_names=["codes", "found_scales", "found_biases"],
            header=LowBitSearchKernel._HEADER,
            source=LowBitSearchKernel._SOURCE,
            compile_options={"math_mode": "safe"},
        )
