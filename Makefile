# Build commands from the Lab 1 handout. Load the toolkit first:
#   module load cuda/13.0.2
NVCC := nvcc

.PHONY: all debug test clean

all: vector_add

vector_add: vector_add.cu
	$(NVCC) -O2 -lineinfo vector_add.cu -o vector_add

debug: vector_add_debug

vector_add_debug: vector_add.cu
	$(NVCC) -O0 -g -G vector_add.cu -o vector_add_debug

test: vector_add vector_add_debug
	./run_tests.sh

clean:
	rm -f vector_add vector_add_debug
