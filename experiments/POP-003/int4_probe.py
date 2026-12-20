"""One exact nonzero affine INT4 product per output, without a quantizer."""
import csv
import sys


def main():
    import mlx.core as mx
    if not mx.metal.is_available():
        sys.exit('Metal device required')
    stream = mx.new_stream(mx.gpu)
    value = 1.0 + 2.0**-11
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['K','N','M','tf32','expected','first_output','mismatched_outputs'])
    failed = False
    with mx.stream(stream):
        for k,n in [(768,768), (4096,4096), (5120,17408), (17408,5120)]:
            # The low nibble at k=0 is one. All other codes and biases are zero.
            word = mx.array([[1]+[0]*(k//8-1)], dtype=mx.uint32)
            weights = mx.repeat(word, n, axis=0)
            scales = mx.ones((n,k//64), dtype=mx.float32)
            biases = mx.zeros_like(scales)
            mx.eval(weights, scales, biases)
            for m in (1,2,4,8):
                x = mx.array([[value]+[0.0]*(k-1)]*m, dtype=mx.float32)
                mx.eval(x)
                for flag in (1,0):
                    with mx.config.scoped_update(MLX_ENABLE_TF32=flag):
                        y = mx.quantized_matmul(x, weights, scales, biases,
                                                transpose=True, group_size=64,
                                                bits=4, mode='affine', stream=stream)
                        mx.eval(y)
                        mx.synchronize(stream)
                        if tuple(y.shape) != (m,n):
                            raise ValueError('unexpected projection shape')
                        rows = y.tolist()
                        misses = sum(v != value for row in rows for v in row)
                        writer.writerow([k,n,m,flag,value,rows[0][0],misses])
                        failed |= flag == 0 and misses > 0
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
