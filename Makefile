NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17

# Block sizes of the kernels from this repository (run make clean after changing them)
BLOCK_X ?= 16
BLOCK_Y ?= 16
GRAD_BLOCK ?= 256
DEFINES = -DBLOCK_X=$(BLOCK_X) -DBLOCK_Y=$(BLOCK_Y) -DGRAD_BLOCK=$(GRAD_BLOCK)

.PHONY: all run clean

all: benchmark

benchmark: benchmark.cu $(wildcard *.cuh) Makefile
	$(NVCC) $(NVCCFLAGS) $(DEFINES) $< -o $@

# Arguments can be passed with e.g. make run ARGS="16 256 28 28"
run: benchmark
	./benchmark $(ARGS)

clean:
	$(RM) benchmark
