#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "tensor.h"

static id<MTLDevice> zt_mtl_device(void) {
  static id<MTLDevice> device;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    device = MTLCreateSystemDefaultDevice();
  });
  return device;
}

static id<MTLCommandQueue> zt_mtl_queue(void) {
  static id<MTLCommandQueue> queue;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    id<MTLDevice> d = zt_mtl_device();
    if (d) {
      queue = [d newCommandQueue];
    }
  });
  return queue;
}

int zt_gpu_available_impl(void) {
  return zt_mtl_device() != nil ? 1 : 0;
}

void *zt_gpu_buffer_alloc(size_t nbytes, float **host_ptr_out) {
  id<MTLDevice> dev = zt_mtl_device();
  if (!dev || !host_ptr_out) {
    return NULL;
  }
  id<MTLBuffer> buf =
      [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  *host_ptr_out = (float *)[buf contents];
  /* Retain so C code can round-trip an opaque handle. */
  return (void *)CFBridgingRetain(buf);
}

void zt_gpu_buffer_release(void *handle) {
  if (!handle) {
    return;
  }
  CFBridgingRelease((__bridge CFTypeRef)(__bridge id)handle);
}

static void zt_gemm_sizes(int transA, int transB, size_t aRows, size_t aCols, size_t bRows,
                         size_t bCols, NSUInteger *rr, NSUInteger *rc, NSUInteger *ic) {
  if (!transA && !transB) {
    assert(aCols == bRows);
    *rr = (NSUInteger)aRows;
    *rc = (NSUInteger)bCols;
    *ic = (NSUInteger)aCols;
  } else if (!transA && transB) {
    assert(aCols == bCols);
    *rr = (NSUInteger)aRows;
    *rc = (NSUInteger)bRows;
    *ic = (NSUInteger)aCols;
  } else if (transA && !transB) {
    assert(aRows == bRows);
    *rr = (NSUInteger)aCols;
    *rc = (NSUInteger)bCols;
    *ic = (NSUInteger)aRows;
  } else {
    assert(0 && "unsupported transpose combination");
  }
}

static Tensor *zt_tensor_create_gpu_nd(size_t ndim, const size_t *dims) {
  Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
  if (!t) {
    return NULL;
  }
  t->ndim = ndim;
  t->dims = (size_t *)malloc(ndim * sizeof(size_t));
  t->strides = (size_t *)malloc(ndim * sizeof(size_t));
  if (!t->dims || !t->strides) {
    free(t->dims);
    free(t->strides);
    free(t);
    return NULL;
  }
  memcpy(t->dims, dims, ndim * sizeof(size_t));

  size_t element_count = 1;
  for (size_t i = ndim; i > 0; i--) {
    t->strides[i - 1] = element_count;
    element_count *= dims[i - 1];
  }
  t->element_count = element_count;

  float *host = NULL;
  void *h = zt_gpu_buffer_alloc(element_count * sizeof(float), &host);
  if (!h) {
    free(t->dims);
    free(t->strides);
    free(t);
    return NULL;
  }
  memset(host, 0, element_count * sizeof(float));
  t->data = host;
  t->device = TENSOR_GPU;
  t->gpu_handle = h;
  return t;
}

Tensor *zt_tensor_clone_gpu(const Tensor *src) {
  assert(src->device == TENSOR_GPU);
  Tensor *out = zt_tensor_create_gpu_nd(src->ndim, src->dims);
  if (!out) {
    return NULL;
  }
  memcpy(out->data, src->data, src->element_count * sizeof(float));
  return out;
}

Tensor *tensor_matmul_gpu(const Tensor *a, const Tensor *b, int transA, int transB) {
  assert(a->device == TENSOR_GPU && b->device == TENSOR_GPU);

  id<MTLDevice> device = zt_mtl_device();
  id<MTLCommandQueue> queue = zt_mtl_queue();
  if (!device || !queue) {
    return NULL;
  }

  size_t nd = a->ndim;

  size_t batch = 1;
  for (size_t i = 0; i + 2 < nd; i++) {
    batch *= a->dims[i];
  }

  size_t *out_dims = (size_t *)malloc(nd * sizeof(size_t));
  for (size_t i = 0; i + 2 < nd; i++) {
    out_dims[i] = a->dims[i];
  }

  size_t aR = a->dims[nd - 2];
  size_t aC = a->dims[nd - 1];
  size_t bR = b->dims[nd - 2];
  size_t bC = b->dims[nd - 1];
  NSUInteger RR = 0, RC = 0, IC = 0;
  zt_gemm_sizes(transA, transB, aR, aC, bR, bC, &RR, &RC, &IC);
  out_dims[nd - 2] = (size_t)RR;
  out_dims[nd - 1] = (size_t)RC;

  Tensor *c = zt_tensor_create_gpu_nd(nd, out_dims);
  free(out_dims);
  if (!c) {
    return NULL;
  }

  id<MTLBuffer> bufA = (__bridge id<MTLBuffer>)a->gpu_handle;
  id<MTLBuffer> bufB = (__bridge id<MTLBuffer>)b->gpu_handle;
  id<MTLBuffer> bufC = (__bridge id<MTLBuffer>)c->gpu_handle;

  MPSMatrixDescriptor *descA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)aR
                                                                      columns:(NSUInteger)aC
                                                                     rowBytes:(NSUInteger)(aC * sizeof(float))
                                                                     dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor *descB = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)bR
                                                                      columns:(NSUInteger)bC
                                                                     rowBytes:(NSUInteger)(bC * sizeof(float))
                                                                     dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor *descC = [MPSMatrixDescriptor matrixDescriptorWithRows:RR
                                                                      columns:RC
                                                                     rowBytes:(NSUInteger)(RC * sizeof(float))
                                                                     dataType:MPSDataTypeFloat32];

  MPSMatrixMultiplication *mult = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                  transposeLeft:(BOOL)transA
                                                                 transposeRight:(BOOL)transB
                                                                     resultRows:RR
                                                                  resultColumns:RC
                                                                interiorColumns:IC
                                                                            alpha:1.0
                                                                             beta:0.0];

  id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
  assert(commandBuffer != nil);

  size_t sliceA = aR * aC;
  size_t sliceB = bR * bC;
  size_t sliceC = (size_t)RR * (size_t)RC;

  for (size_t bi = 0; bi < batch; bi++) {
    NSUInteger offA = (NSUInteger)(bi * sliceA * sizeof(float));
    NSUInteger offB = (NSUInteger)(bi * sliceB * sizeof(float));
    NSUInteger offC = (NSUInteger)(bi * sliceC * sizeof(float));

    MPSMatrix *left =
        [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:descA];
    MPSMatrix *right =
        [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:descB];
    MPSMatrix *result =
        [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:descC];

    [mult encodeToCommandBuffer:commandBuffer leftMatrix:left rightMatrix:right resultMatrix:result];
  }

  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];

  return c;
}
