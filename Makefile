CC = cc
CFLAGS = -Wall -Wextra -std=c99 -Iinclude
LDFLAGS = -lm

USE_METAL ?= 0

GPU_OBJ :=
GPU_LDFLAGS :=

ifeq ($(USE_METAL),1)
  CFLAGS += -DZT_METAL=1
  GPU_LDFLAGS = -framework Foundation -framework Metal -framework MetalPerformanceShaders
  GPU_OBJ = src/tensor_gpu.o
endif

all: examples/example

examples/example: examples/example.c src/tensor.c $(GPU_OBJ)
	$(CC) $(CFLAGS) examples/example.c src/tensor.c $(GPU_OBJ) -o $@ $(LDFLAGS) $(GPU_LDFLAGS)

src/tensor_gpu.o: src/tensor_gpu.m
	$(CC) $(CFLAGS) -fobjc-arc -c $< -o $@

examples/bench_matmul: examples/bench_matmul.c src/tensor.c src/tensor_gpu.o
	$(CC) $(CFLAGS) -DZT_METAL=1 examples/bench_matmul.c src/tensor.c src/tensor_gpu.o -o $@ $(LDFLAGS) -framework Foundation -framework Metal -framework MetalPerformanceShaders

bench: examples/bench_matmul
	./examples/bench_matmul

run: all
	./examples/example

clean:
	rm -f examples/example examples/bench_matmul src/tensor_gpu.o

.PHONY: all run clean bench
