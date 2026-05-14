#include <stdio.h>

#include "tensor.h"

static void print_2d(const char* name, const Tensor* t) {
  printf("%s [%zux%zu]:\n", name, t->dims[0], t->dims[1]);
  for (size_t i = 0; i < t->dims[0]; i++) {
    printf("  ");
    for (size_t j = 0; j < t->dims[1]; j++) {
      printf("%7.2f ", t->data[i * t->dims[1] + j]);
    }
    printf("\n");
  }
}

int main(void) {
  /* One full forward pass of a tiny linear layer:
       x: [B=2, in=3]
       W: [in=3, out=2]
       b: [out=2]
       y = relu(x @ W + b)
       loss = mse(y, target)                                          */

  /* Input batch of 2 examples, each with 3 features. */
  size_t x_dims[] = {2, 3};
  float x_data[] = {
      1, 2, 3,    /* example 0 */
      4, 5, 6,    /* example 1 */
  };
  Tensor* x = tensor_from_array(2, x_dims, x_data);

  /* Layer weight: 3 inputs -> 2 outputs. */
  size_t W_dims[] = {3, 2};
  float W_data[] = {
      0.10f, -0.20f,
      0.30f,  0.40f,
      -0.50f, 0.60f,
  };
  Tensor* W = tensor_from_array(2, W_dims, W_data);

  /* Bias, one per output unit. */
  size_t b_dims[] = {2};
  float b_data[] = {1.0f, -1.0f};
  Tensor* b = tensor_from_array(1, b_dims, b_data);

  /* === Forward pass, three calls === */
  Tensor* z = tensor_matmul(x, W);       /* [2, 2] : x @ W            */
  Tensor* z_b = tensor_add_bias(z, b);   /* [2, 2] : z + bias (per row) */
  Tensor* y = tensor_relu(z_b);          /* [2, 2] : relu(...)        */

  print_2d("x", x);
  print_2d("W", W);
  printf("b      = [ %.2f  %.2f ]\n", b->data[0], b->data[1]);
  printf("\n");
  print_2d("x @ W       (z)", z);
  print_2d("z + bias    (z_b)", z_b);
  print_2d("relu(z_b)   (y)", y);

  /* === Loss against a made-up target === */
  size_t t_dims[] = {2, 2};
  float t_data[] = {
      0.0f, 1.0f,
      2.0f, 3.0f,
  };
  Tensor* target = tensor_from_array(2, t_dims, t_data);

  float loss = tensor_mse_loss(y, target);
  printf("\nMSE(y, target) = %.4f\n", loss);

  tensor_destroy(x);
  tensor_destroy(W);
  tensor_destroy(b);
  tensor_destroy(z);
  tensor_destroy(z_b);
  tensor_destroy(y);
  tensor_destroy(target);
  return 0;
}
