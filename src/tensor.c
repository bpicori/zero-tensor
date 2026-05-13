#include "tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t dtype_size(TensorDataType dtype) {
  switch (dtype) {
    case DTYPE_BF16:
      return 2;
    case DTYPE_F32:
      return 4;
  }
  return 0;
}

Tensor* tensor_create(size_t ndim, const size_t* dims, TensorDataType dtype) {
  Tensor* t = malloc(sizeof(Tensor));
  t->ndim = ndim;
  t->dtype = dtype;
  t->elem_size = dtype_size(dtype);
  t->dims = malloc(ndim * sizeof(size_t));
  t->strides = malloc(ndim * sizeof(size_t));
  memcpy(t->dims, dims, ndim * sizeof(size_t));

  /* Row-major (C-order) strides, counted in elements (not bytes).
     The last dim has stride 1; each earlier dim multiplies by the size
     of all dims to its right. */
  size_t numel = 1;
  for (size_t i = ndim; i > 0; i--) {
    t->strides[i - 1] = numel;
    numel *= dims[i - 1];
  }

  t->data = calloc(numel, t->elem_size);
  return t;
}

void tensor_destroy(Tensor* t) {
  if (!t) return;
  free(t->dims);
  free(t->strides);
  free(t->data);
  free(t);
}

void tensor_print_shape(const Tensor* t) {
  printf("Tensor(shape=[");
  for (size_t i = 0; i < t->ndim; i++) {
    printf("%zu%s", t->dims[i], i + 1 < t->ndim ? ", " : "");
  }
  printf("], strides=[");
  for (size_t i = 0; i < t->ndim; i++) {
    printf("%zu%s", t->strides[i], i + 1 < t->ndim ? ", " : "");
  }
  printf("], dtype=%s)\n", t->dtype == DTYPE_F32 ? "f32" : "bf16");
}
