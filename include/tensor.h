#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

typedef struct {
  size_t ndim;
  size_t element_count;     /* total element count = product of dims, cached */
  size_t* dims;
  size_t* strides;
  float* data;
} Tensor;

/* ------------------------------------------------------------------ */
/* Creation / destruction                                              */
/* ------------------------------------------------------------------ */
Tensor* tensor_create(size_t ndim, const size_t* dims);
Tensor* tensor_rand(size_t ndim, const size_t* dims);
Tensor* tensor_from_array(size_t ndim, const size_t* dims, const float* data);
Tensor* tensor_clone(const Tensor* t);
void tensor_destroy(Tensor* t);

/* ------------------------------------------------------------------ */
/* Indexing / shape                                                    */
/* ------------------------------------------------------------------ */
float tensor_get(const Tensor* t, const size_t* idx);
void tensor_set(Tensor* t, const size_t* idx, float v);
Tensor* tensor_reshape(const Tensor* t, size_t ndim, const size_t* dims);

/* ------------------------------------------------------------------ */
/* Element-wise math (same-shape, no broadcasting)                     */
/* ------------------------------------------------------------------ */
Tensor* tensor_add(const Tensor* a, const Tensor* b);
Tensor* tensor_sub(const Tensor* a, const Tensor* b);
Tensor* tensor_mul(const Tensor* a, const Tensor* b); /* Hadamard, not matmul */
Tensor* tensor_scalar_mul(const Tensor* a, float s);
Tensor* tensor_scalar_add(const Tensor* a, float s);

/* ------------------------------------------------------------------ */
/* Reductions                                                          */
/* ------------------------------------------------------------------ */
float tensor_sum(const Tensor* t);
float tensor_mean(const Tensor* t);
float tensor_max(const Tensor* t);
size_t tensor_argmax(const Tensor* t);

/* ------------------------------------------------------------------ */
/* Linear algebra                                                      */
/* ------------------------------------------------------------------ */
/* Batched matmul. Treats the last two dims of each tensor as the      */
/* matrix; all leading dims are "batch" and must match exactly.        */
/*   a: [..., M, K]   b: [..., K, N]   ->   out: [..., M, N]           */
Tensor* tensor_matmul(const Tensor* a, const Tensor* b);

/* Reorder axes. `axis_order[i]` says which source axis becomes new    */
/* axis i. For 2D transpose: tensor_permute(t, (size_t[]){1, 0}).      */
Tensor* tensor_permute(const Tensor* t, const size_t* axis_order);

/* ------------------------------------------------------------------ */
/* Activations / loss                                                  */
/* ------------------------------------------------------------------ */
Tensor* tensor_relu(const Tensor* t);
float tensor_mse_loss(const Tensor* pred, const Tensor* target);

/* ------------------------------------------------------------------ */
/* Broadcasting (bias-only)                                            */
/* ------------------------------------------------------------------ */
Tensor* tensor_add_bias(const Tensor* mat /*[B,N]*/,
                        const Tensor* bias /*[N]*/);

/* ------------------------------------------------------------------ */
/* Backward (manual gradients — one per forward op)                    */
/* ------------------------------------------------------------------ */
Tensor* tensor_matmul_backward_a(const Tensor* grad_out, const Tensor* b);
Tensor* tensor_matmul_backward_b(const Tensor* a, const Tensor* grad_out);
Tensor* tensor_relu_backward(const Tensor* grad_out, const Tensor* input);
Tensor* tensor_add_bias_backward_bias(const Tensor* grad_out);
Tensor* tensor_mse_loss_backward(const Tensor* pred, const Tensor* target);

/* ------------------------------------------------------------------ */
/* Optimizer (in-place)                                                */
/* ------------------------------------------------------------------ */
void tensor_sgd_step(Tensor* param, const Tensor* grad, float lr);

/* ------------------------------------------------------------------ */
/* Misc                                                                */
/* ------------------------------------------------------------------ */
void tensor_seed(unsigned int seed);
void tensor_print_shape(const Tensor* t);

#endif
