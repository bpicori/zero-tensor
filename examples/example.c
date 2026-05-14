#include <stdio.h>

#include "tensor.h"

int main(void) {
  size_t dims[] = {2, 3, 4};

  Tensor* z = tensor_create(3, dims);
  tensor_print_shape(z);
  printf("zeros first 4 values: %.4f %.4f %.4f %.4f\n", z->data[0], z->data[1],
         z->data[2], z->data[3]);
  tensor_destroy(z);

  tensor_seed(42);
  Tensor* r = tensor_rand(3, dims);
  tensor_print_shape(r);
  printf("rand  first 4 values: %.4f %.4f %.4f %.4f\n", r->data[0], r->data[1],
         r->data[2], r->data[3]);
  tensor_destroy(r);

  return 0;
}
