#include <stdio.h>

#include "tensor.h"

int main(void) {
  /* A 5D tensor — think [batch, channels, depth, height, width],
     like a batch of 3D volumes (MRI scans, voxel grids, video). */
  size_t dims[] = {2, 3, 4, 5, 6};
  Tensor* t = tensor_create(5, dims);
  tensor_print_shape(t);

  /* Write the *last* element: logical index [1, 2, 3, 4, 5].
     Max valid index per dim is dims[i]-1, so this is the corner. */
  size_t idx[] = {1, 2, 3, 4, 5};
  tensor_set(t, idx, 99.0f);

  printf("tensor_get([1,2,3,4,5]) = %.1f\n", tensor_get(t, idx));

  /* Same value, looked up directly in the flat buffer.
     offset = 1*strides[0] + 2*strides[1] + 3*strides[2]
            + 4*strides[3] + 5*strides[4]
            = 1*360 + 2*120 + 3*30 + 4*6 + 5*1
            = 719 (the last slot — buffer has 2*3*4*5*6 = 720 floats) */
  printf("t->data[719]            = %.1f\n", t->data[719]);

  tensor_destroy(t);
  return 0;
}
