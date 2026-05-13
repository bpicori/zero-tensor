CC = cc
CFLAGS = -Wall -Wextra -std=c99 -Iinclude
LDFLAGS = -lm

all: examples/example

examples/example: examples/example.c src/tensor.c
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

run: all
	./examples/example

clean:
	rm -f examples/example

.PHONY: all run clean
