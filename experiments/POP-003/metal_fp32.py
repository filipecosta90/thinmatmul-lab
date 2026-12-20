"""Experimental, bounded ordinary FP32 projections. No public backend changes."""
SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    uint m = thread_position_in_grid.z;
    threadgroup float partial[32];
    float sum = 0.0f;
    for (uint k = lane; k < K; k += 32) {
        sum = metal::fma(weights[row*K + k], activations[m*K + k], sum);
    }
    partial[lane] = sum;
    for (uint stride = 16; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) partial[lane] += partial[lane + stride];
    }
    if (lane == 0) output[m*N + row] = partial[0];
"""


def make_op(mx, stream):
    kernel = mx.fast.metal_kernel(
        name='thinlab_fp32_tree32', input_names=['weights', 'activations'],
        output_names=['output'], source=SOURCE, ensure_row_contiguous=True,
        compile_options={'math_mode': 'safe'})

    def project(w, x):
        if w.ndim != 2 or x.ndim != 2 or w.dtype != mx.float32 or x.dtype != mx.float32:
            raise ValueError('expected rank-two FP32 weights and activations')
        n, k = w.shape
        m, features = x.shape
        if not (1 <= m <= 8 and 1 <= k <= 768 and 1 <= n <= 768 and k == features):
            raise ValueError('unsupported experimental shape')
        return kernel(inputs=[w, x], template=[('K', k), ('N', n)],
                      grid=(32, n, m), threadgroup=(32, 1, 1), stream=stream,
                      output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]

    return project
