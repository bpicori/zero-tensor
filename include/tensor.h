#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
  DTYPE_BF16,
  DTYPE_F32,
} TensorDataType;

typedef struct {
  size_t ndim;
  size_t* dims;
  size_t* strides;
  uint8_t* data;
  TensorDataType dtype;
  size_t elem_size;
} Tensor;

Tensor* tensor_create(size_t ndim, const size_t* dims, TensorDataType dtype);
void tensor_destroy(Tensor* tensor);

void tensor_print_shape(const Tensor* tensor);

#endif
