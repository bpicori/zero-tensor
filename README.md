# zero-tensor

A tiny tensor library in C, written from scratch

## Build

```
make run
```

### GPU on macOS (Metal / MPS)

On Apple platforms you can optionally compile **matrix multiply** (forward and backward) to run on the GPU via Metal Performance Shaders (`MPSMatrixMultiplication`). Shared-memory `MTLBuffer` allocations keep a host-visible `float*` (`data`) with synchronous encode + `waitUntilCompleted` per call.

```sh
make USE_METAL=1 run
```

API:

- `tensor_gpu_available()` — non-zero if the build includes Metal and a default device exists
- `tensor_move_to_gpu(Tensor*)` / `tensor_move_to_cpu(Tensor*)` — in-place migration of backing storage
- All **non-matmul** ops still require **CPU** tensors (`tensor_add`, `tensor_relu`, `tensor_mse_loss`, etc.)

Benchmark (1024×1024 `tensor_matmul`; always links Metal for this binary):

```sh
make bench
```

## What's in it

- Tensor struct: shape, strides, flat float buffer, optional `TensorDevice` (CPU/GPU) + Metal buffer handle
- Creation: zeros, rand, from-array, clone
- Indexing: get / set by multi-index
- Element-wise: add, sub, mul, scalar add/mul
- Reductions: sum, mean, max, argmax
- Linear algebra: N-D batched matmul, permute (any-rank transpose)
- Activations + loss: relu, MSE, add-bias (broadcasts across leading dims onto last dim)
- Manual backward functions for every forward op
- SGD optimizer

The current example trains a two-layer MLP on XOR and drives the loss to zero.
