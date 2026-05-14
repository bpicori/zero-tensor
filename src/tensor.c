#include "tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Tensor* tensor_create(size_t ndim, const size_t* dims) {
  Tensor* t = malloc(sizeof(Tensor));
  t->ndim = ndim;
  t->dims = malloc(ndim * sizeof(size_t));
  t->strides = malloc(ndim * sizeof(size_t));
  memcpy(t->dims, dims, ndim * sizeof(size_t));

  /* Row-major (C-order) strides, counted in elements.
     The last dim has stride 1; each earlier dim multiplies by the size
     of all dims to its right. */
  size_t numel = 1;
  for (size_t i = ndim; i > 0; i--) {
    t->strides[i - 1] = numel;
    numel *= dims[i - 1];
  }

  t->data = calloc(numel, sizeof(float));
  return t;
}

Tensor* tensor_rand(size_t ndim, const size_t* dims) {
  Tensor* t = tensor_create(ndim, dims);

  size_t numel = 1;
  for (size_t i = 0; i < ndim; i++) numel *= dims[i];

  for (size_t i = 0; i < numel; i++) {
    t->data[i] = (float)rand() / ((float)RAND_MAX + 1.0f);
  }
  return t;
}

float tensor_get(const Tensor* t, const size_t* idx) {
  size_t offset = 0;
  for (size_t i = 0; i < t->ndim; i++) {
    offset += idx[i] * t->strides[i];
  }
  return t->data[offset];
}

void tensor_set(Tensor* t, const size_t* idx, float v) {
  size_t offset = 0;
  for (size_t i = 0; i < t->ndim; i++) {
    offset += idx[i] * t->strides[i];
  }
  t->data[offset] = v;
}

void tensor_seed(unsigned int seed) { srand(seed); }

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
  printf("])\n");
}
