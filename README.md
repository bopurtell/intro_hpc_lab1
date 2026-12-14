# Lab 1: GPU Vector Addition

CUDA vector addition (`z[i] = x[i] + y[i]`), one thread per element, 256 threads per block, checked against a CPU version.

## Build and run

On a HiPerGator GPU node:

```bash
module load cuda/13.0.2
nvcc -O2 -lineinfo vector_add.cu -o vector_add
./vector_add 1000          # ./vector_add N [reps], reps = timing runs (default 20, 0 = skip timing)
```

`make all debug && ./run_tests.sh` runs all the test cases below, compute-sanitizer, and timing.

Debug build for compute-sanitizer:

```bash
nvcc -O0 -g -G vector_add.cu -o vector_add_debug
compute-sanitizer --tool memcheck ./vector_add_debug 1000
```

## Environment

- NVIDIA B200 (compute capability 10.0), driver 580.178.04
- CUDA 13.0 (V13.0.88), g++ 11.5.0
- HiPerGator node c0903a-s25, 1 GPU / 4 CPU cores / 16 GB

## Results

Output from the run is in `logs/run_20261214_075833.log`.

### Correctness

Every element is compared to the CPU result with a tolerance of 1e-5. The inputs depend on `i` (`x[i] = 0.001 * (i % 1000)`, `y[i] = 0.5 + 0.002 * (i % 777)`) so that indexing the wrong element would give a wrong answer.

| N | Case | Blocks | Result |
|---:|---|---:|---|
| 1 | smallest input | 1 | PASS |
| 255 | less than one block | 1 | PASS |
| 256 | exactly one block | 1 | PASS |
| 257 | one past a block | 2 | PASS |
| 1000 | not a multiple of 256 | 4 | PASS |
| 100,000,003 | large | 390,626 | PASS |

compute-sanitizer memcheck: 0 errors for N = 1000 and N = 257.

### Timing

N = 100,000,003, 256 threads per block. 3 warm-up launches, then the average of 20 runs.

| Measurement | What's included | Timer | Avg (ms) |
|---|---|---|---:|
| Kernel only | just the kernel | CUDA events | 0.3157 |
| GPU with transfers | copy x, y to GPU + kernel + copy z back | std::chrono | 99.0161 |
| CPU | sequential loop | std::chrono | 90.1632 |

Speedup over the CPU is 285.6x for the kernel alone but 0.91x once the memory copies are included, so the GPU is actually slower overall. The kernel works out to about 3800 GB/s (3 arrays x N x 4 bytes / 0.3157 ms), and copying the ~1.2 GB of data takes about 310x longer than the kernel. For a single vector add the copies cost more than just doing it on the CPU; the GPU only helps if the data stays on it for more work. GPU timing doesn't include cudaMalloc or CUDA startup.

## Ceiling division and the bounds guard

Each thread's index is `i = blockIdx.x * blockDim.x + threadIdx.x` (block number x block size + position in the block), so every element gets its own thread.

`numBlocks = (N + 255) / 256` rounds up. Plain `N / 256` rounds down, so for N = 1000 it only launches 3 blocks (768 threads) and for N = 255 it launches 0. Rounding up means the last block can have extra threads past the end of the array, and `if (i < N)` keeps those from reading or writing out of bounds.

I checked both by breaking them on purpose (`experiments/`, output in `experiments/experiments.log`):

- `N / 256` with N = 1000: FAIL, `Mismatch at i=768`
- `N / 256` with N = 255: launch error, `invalid argument`
- no `if (i < N)` with N = 1000: still says PASS, but compute-sanitizer finds 25 out-of-bounds errors (`Invalid __global__ read ... by thread (232,0,0) in block (3,0,0)`)

So a missing guard doesn't show up in the normal test; you need compute-sanitizer to catch it.

## Problem encountered

_TODO: write this one yourself._

## AI use

_TODO: review/edit._

I used an AI coding assistant (Claude Code). It wrote the Makefile and run_tests.sh (marked AI-ASSISTED in their headers), the broken test versions in `experiments/`, and the first version of vector_add.cu based on the handout's reference code, which was then simplified and re-commented (some by hand, some by asking the AI). It also drafted this README. Everything was verified by compiling and running it on the HiPerGator B200 node above; all numbers here come from those runs.
