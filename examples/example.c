#include <stdio.h>

#include "tensor.h"

int main(void) {
  size_t dims[] = {2, 3, 4};
  Tensor* t = tensor_create(3, dims, DTYPE_F32);

  tensor_print_shape(t);
  printf("elem_size = %zu bytes\n", t->elem_size);

  tensor_destroy(t);
  return 0;
}
