#include <stdio.h>

#include "tensor.h"

/* Two-layer MLP learning XOR — the canonical proof that gradients flow
   correctly through multiple layers.
       x       : [4, 2]   (the four XOR truth-table rows)
       W1, b1  : [2, 8] / [8]
       W2, b2  : [8, 1] / [1]
       y = (relu(x @ W1 + b1)) @ W2 + b2
       target  : [4, 1] = {0, 1, 1, 0}                                  */

int main(void) {
  tensor_seed(42);

  size_t in_dims[] = {4, 2};
  float x_data[] = {
      0, 0,
      0, 1,
      1, 0,
      1, 1,
  };
  Tensor* x = tensor_from_array(2, in_dims, x_data);

  size_t out_dims[] = {4, 1};
  float t_data[] = {0, 1, 1, 0};
  Tensor* target = tensor_from_array(2, out_dims, t_data);

  /* Random init in [0,1), then shift to [-0.5, 0.5) so weights can be
     either sign. (Centered init is essential for ReLU networks.)       */
  size_t W1_dims[] = {2, 8};
  size_t b1_dims[] = {8};
  size_t W2_dims[] = {8, 1};
  size_t b2_dims[] = {1};
  Tensor* W1 = tensor_rand(2, W1_dims);
  Tensor* b1 = tensor_rand(1, b1_dims);
  Tensor* W2 = tensor_rand(2, W2_dims);
  Tensor* b2 = tensor_rand(1, b2_dims);
  for (size_t i = 0; i < W1->element_count; i++) W1->data[i] -= 0.5f;
  for (size_t i = 0; i < b1->element_count; i++) b1->data[i] -= 0.5f;
  for (size_t i = 0; i < W2->element_count; i++) W2->data[i] -= 0.5f;
  for (size_t i = 0; i < b2->element_count; i++) b2->data[i] -= 0.5f;

  const float lr = 0.1f;
  const int steps = 2000;

  for (int step = 0; step <= steps; step++) {
    /* === Forward === */
    Tensor* z1 = tensor_matmul(x, W1);      /* [4, 8] */
    Tensor* z1_b = tensor_add_bias(z1, b1); /* [4, 8] */
    Tensor* h = tensor_relu(z1_b);          /* [4, 8] = hidden */
    Tensor* z2 = tensor_matmul(h, W2);      /* [4, 1] */
    Tensor* y = tensor_add_bias(z2, b2);    /* [4, 1] (no final ReLU) */
    float loss = tensor_mse_loss(y, target);

    /* === Backward — gradients flow right-to-left through every op === */
    Tensor* grad_y = tensor_mse_loss_backward(y, target);  /* [4, 1] */

    /* Output layer: y = h @ W2 + b2 */
    Tensor* grad_b2 = tensor_add_bias_backward_bias(grad_y);     /* [1]    */
    Tensor* grad_W2 = tensor_matmul_backward_b(h, grad_y);       /* [8, 1] */
    Tensor* grad_h = tensor_matmul_backward_a(grad_y, W2);       /* [4, 8] */
    /*                                                             ↑↑↑
       This is the layer-to-layer transfer: take the loss gradient at
       layer 2's input (grad_y) and translate it into a gradient at
       layer 1's output (grad_h). This call did not appear in the
       single-layer example. It is the heart of backprop.               */

    /* Hidden layer: h = relu(x @ W1 + b1) */
    Tensor* grad_z1_b = tensor_relu_backward(grad_h, z1_b);      /* [4, 8] */
    Tensor* grad_b1 = tensor_add_bias_backward_bias(grad_z1_b);  /* [8]    */
    Tensor* grad_W1 = tensor_matmul_backward_b(x, grad_z1_b);    /* [2, 8] */

    /* === Update all four parameter tensors === */
    tensor_sgd_step(W1, grad_W1, lr);
    tensor_sgd_step(b1, grad_b1, lr);
    tensor_sgd_step(W2, grad_W2, lr);
    tensor_sgd_step(b2, grad_b2, lr);

    if (step % 200 == 0 || step == steps) {
      printf("step %4d   loss = %.6f\n", step, loss);
    }

    tensor_destroy(z1);
    tensor_destroy(z1_b);
    tensor_destroy(h);
    tensor_destroy(z2);
    tensor_destroy(y);
    tensor_destroy(grad_y);
    tensor_destroy(grad_b2);
    tensor_destroy(grad_W2);
    tensor_destroy(grad_h);
    tensor_destroy(grad_z1_b);
    tensor_destroy(grad_b1);
    tensor_destroy(grad_W1);
  }

  /* Final predictions on the XOR truth table. */
  Tensor* z1 = tensor_matmul(x, W1);
  Tensor* z1_b = tensor_add_bias(z1, b1);
  Tensor* h = tensor_relu(z1_b);
  Tensor* z2 = tensor_matmul(h, W2);
  Tensor* y = tensor_add_bias(z2, b2);

  printf("\nfinal predictions:\n");
  for (size_t i = 0; i < 4; i++) {
    printf("  [%g %g]  ->  %.4f   (target %g)\n", x->data[i * 2],
           x->data[i * 2 + 1], y->data[i], target->data[i]);
  }

  tensor_destroy(z1);
  tensor_destroy(z1_b);
  tensor_destroy(h);
  tensor_destroy(z2);
  tensor_destroy(y);
  tensor_destroy(x);
  tensor_destroy(target);
  tensor_destroy(W1);
  tensor_destroy(b1);
  tensor_destroy(W2);
  tensor_destroy(b2);
  return 0;
}
