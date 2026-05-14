#include <stdio.h>

#include "tensor.h"

static void print_flat(const char* name, const Tensor* t) {
  printf("%-12s = [", name);
  for (size_t i = 0; i < t->dims[0]; i++) {
    printf(" %5.1f", t->data[i]);
  }
  printf(" ]\n");
}

int main(void) {
  /* Two flat 1D tensors, same shape. */
  size_t dims[] = {4};
  float a_data[] = {1, 2, 3, 4};
  float b_data[] = {10, 20, 30, 40};

  Tensor* a = tensor_from_array(1, dims, a_data);
  Tensor* b = tensor_from_array(1, dims, b_data);
  print_flat("a", a);
  print_flat("b", b);

  /* === Element-wise binary ops === */
  Tensor* sum_ab = tensor_add(a, b);   /* [11, 22, 33, 44] */
  Tensor* dif_ab = tensor_sub(b, a);   /* [ 9, 18, 27, 36] */
  Tensor* hmd_ab = tensor_mul(a, b);   /* [10, 40, 90, 160] (Hadamard) */
  print_flat("a + b", sum_ab);
  print_flat("b - a", dif_ab);
  print_flat("a * b", hmd_ab);

  /* === Element-wise scalar ops === */
  Tensor* a2 = tensor_scalar_mul(a, 2.0f); /* [2, 4, 6, 8] */
  Tensor* a5 = tensor_scalar_add(a, 5.0f); /* [6, 7, 8, 9] */
  print_flat("a * 2", a2);
  print_flat("a + 5", a5);

  /* === Reductions (return scalars) === */
  printf("\n");
  printf("sum(a)    = %.2f   (expect 10.00)\n", tensor_sum(a));
  printf("mean(a)   = %.2f   (expect  2.50)\n", tensor_mean(a));
  printf("max(a)    = %.2f   (expect  4.00)\n", tensor_max(a));
  printf("argmax(a) = %zu      (expect 3, the index of 4.0)\n",
         tensor_argmax(a));

  tensor_destroy(a);
  tensor_destroy(b);
  tensor_destroy(sum_ab);
  tensor_destroy(dif_ab);
  tensor_destroy(hmd_ab);
  tensor_destroy(a2);
  tensor_destroy(a5);
  return 0;
}
