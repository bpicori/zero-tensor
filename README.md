# zero-tensor

A tiny tensor library in C, written from scratch.


## Build

```
make run
```

## What's in it

- Tensor struct: shape, strides, flat float buffer
- Creation: zeros, rand, from-array, clone
- Indexing: get / set by multi-index
- Element-wise: add, sub, mul, scalar add/mul
- Reductions: sum, mean, max, argmax
- Linear algebra: N-D batched matmul, permute (any-rank transpose)
- Activations + loss: relu, MSE, add-bias (broadcasts across leading dims onto last dim)
- Manual backward functions for every forward op
- SGD optimizer

The current example trains a two-layer MLP on XOR and drives the loss to zero. That's the proof the forward + backward + update pipeline hangs together end-to-end.


