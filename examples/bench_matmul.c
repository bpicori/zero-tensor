#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "tensor.h"

static double max_abs_diff(const Tensor* a, const Tensor* b) {
  size_t n = a->element_count;
  double m = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = fabs((double)a->data[i] - (double)b->data[i]);
    if (d > m) m = d;
  }
  return m;
}

int main(void) {
  if (!tensor_gpu_available()) {
    printf("No Metal GPU device available.\n");
    return 0;
  }

  tensor_seed(1);
  const size_t n = 1024;
  size_t dims[] = {n, n};

  Tensor* a = tensor_rand(2, dims);
  Tensor* b = tensor_rand(2, dims);

  clock_t t0 = clock();
  Tensor* c_cpu = tensor_matmul(a, b);
  clock_t t1 = clock();
  double cpu_ms = (double)(t1 - t0) * 1000.0 / (double)CLOCKS_PER_SEC;

  Tensor* a_g = tensor_clone(a);
  Tensor* b_g = tensor_clone(b);
  tensor_move_to_gpu(a_g);
  tensor_move_to_gpu(b_g);

  t0 = clock();
  Tensor* c_gpu = tensor_matmul(a_g, b_g);
  t1 = clock();
  double gpu_ms = (double)(t1 - t0) * 1000.0 / (double)CLOCKS_PER_SEC;

  tensor_move_to_cpu(c_gpu);

  double err = max_abs_diff(c_cpu, c_gpu);

  printf("matmul %zux%zu float32\n", n, n);
  printf("  CPU: %.3f ms\n", cpu_ms);
  printf("  GPU: %.3f ms (incl. sync)\n", gpu_ms);
  printf("  max |CPU - GPU|: %g\n", err);

  tensor_destroy(a);
  tensor_destroy(b);
  tensor_destroy(c_cpu);
  tensor_destroy(a_g);
  tensor_destroy(b_g);
  tensor_destroy(c_gpu);
  return 0;
}
