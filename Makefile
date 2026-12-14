# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 1
# Module: "Makefile"
# Build targets for [vector_add] (release) and [vector_add_debug] (Compute Sanitizer).
#
# AI-ASSISTED: this Makefile was written with an AI coding assistant.
# It only wraps the build commands given in the Lab 1 handout, so it's the
# kind of boilerplate that made sense to hand off. Verified by building and
# running both targets on a HiPerGator B200 node.
#
# Load the toolkit first:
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
