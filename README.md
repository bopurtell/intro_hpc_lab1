# Lab 1 — Correct GPU Vector Addition

Single-precision `z[i] = x[i] + y[i]` for `0 <= i < N` in CUDA, one thread per
element, 256 threads per block, verified element-by-element against a
sequential CPU reference.

## Files

| File | Purpose |
|---|---|
| `vector_add.cu` | CPU reference, verifier, CUDA kernel, host driver, timing |
| `Makefile` | `make` (release), `make debug` (sanitizer build), `make test` |
| `run_tests.sh` | Runs all correctness cases, Compute Sanitizer and timing; logs to `logs/` |
| `logs/` | Captured output from actual runs |
| `experiments/` | Deliberately broken variants used to confirm the tests catch bugs |

## Environment (recorded from the actual run, `logs/run_20261214_075833.log`)

| Item | Value |
|---|---|
| Cluster | UF HiPerGator, compute node `c0903a-s25` (Slurm partition `hpg-b200`) |
| Allocation | 1 GPU, 4 CPU cores, 16 GB RAM |
| GPU | NVIDIA B200, 183,359 MiB, compute capability 10.0 |
| Driver | 580.178.04 |
| CUDA toolkit | 13.0 (V13.0.88), `module load cuda/13.0.2` |
| Host compiler | g++ (GCC) 11.5.0 |

## Build and run

Run on a GPU compute node (not a login node):

```bash
module load cuda/13.0.2
nvcc -O2 -lineinfo vector_add.cu -o vector_add          # = make
nvcc -O0 -g -G vector_add.cu -o vector_add_debug        # = make debug

./vector_add N [reps]      # reps = timing repetitions (default 20, 0 = correctness only)
./run_tests.sh             # full test suite; LARGE_N=<n> ./run_tests.sh to change the large case
```

Exit status: `0` = PASS, `1` = FAIL, CUDA error or invalid arguments.

## Correctness tests (256 threads per block)

Inputs: `x[i] = 0.001 * (i % 1000)`, `y[i] = 0.5 + 0.002 * (i % 777)`. The
inputs vary with `i` so that an indexing bug produces a wrong value (with
constant inputs, every element has the same correct answer and a wrong index
would go unnoticed). Every element is compared to the CPU result with
tolerance `1e-5`.

| N | Boundary condition | Blocks | Result |
|---:|---|---:|---|
| 1 | Minimum positive input | 1 | PASS |
| 255 | Smaller than one block | 1 | PASS |
| 256 | Exactly one block | 1 | PASS |
| 257 | One element past a block | 2 | PASS |
| 1000 | Not divisible by 256 | 4 | PASS |
| 100,000,003 | Large, not divisible by 256 | 390,626 | PASS |
| 0 | Invalid input | — | Rejected with usage message, exit 1 |

**Compute Sanitizer** (`compute-sanitizer --tool memcheck ./vector_add_debug N 0`):
`ERROR SUMMARY: 0 errors` for N = 1000 and N = 257.

## Timing

N = 100,000,003 (≈400 MB per vector), 256 threads/block, 390,626 blocks.
3 warm-up kernel launches, then 20 timed repetitions of each measurement (averages reported).

| Measurement | What it covers | Timer | Avg (ms) |
|---|---|---|---:|
| Kernel only | One `vecadd_kernel` launch | CUDA events around the launch | 0.3157 |
| Complete GPU path | H2D copy of x and y + kernel + `cudaDeviceSynchronize` + D2H copy of z | `std::chrono::steady_clock` on host | 99.0161 |
| CPU baseline | Sequential `vecadd_cpu` (single thread, `-O2`) | `std::chrono::steady_clock` | 90.1632 |

The complete-GPU-path timing excludes one-time setup (CUDA context creation
and `cudaMalloc`). Host buffers are ordinary pageable `std::vector` memory.

- Speedup vs. CPU, kernel only: **285.63×**
- Speedup vs. CPU, including transfers: **0.91×** (slower than the CPU)
- Effective kernel bandwidth (calculated by hand): 3 × N × 4 bytes / 0.3157 ms ≈ **3800 GB/s**

Interpretation: vector addition does one add per 12 bytes moved, so it is
limited by memory bandwidth. On the GPU, the kernel itself is very fast;
moving ~1.2 GB across PCIe takes ~310× longer than the kernel. For a
single vector add, the transfers cost more than the CPU spends doing
the whole computation. A GPU pays off when data stays on the device
across many operations.

## Why ceiling division and the bounds guard

- `threadIdx.x` is the thread's position within its block, `blockIdx.x` the
  block's position within the grid, `blockDim.x` the threads per block.
  `i = blockIdx.x * blockDim.x + threadIdx.x` gives every thread a unique
  global index, so each thread owns exactly one element.
- `numBlocks = (N + 255) / 256` rounds up. Plain `N / 256` truncates and
  launches too few threads whenever N is not a multiple of 256 (for N < 256
  it launches **zero** blocks).
- Rounding up launches up to 255 extra threads in the last block.
  `if (i < N)` stops those threads from reading or writing past the end of
  the arrays.

### Evidence: deliberately broken variants (`experiments/`, output in `experiments/experiments.log`)

| Variant | Test | Observed |
|---|---|---|
| Truncating division `N / 256` | `./bug_floor_div 1000 0` | `numBlocks=3`, `Mismatch at i=768: got 0.000000, expected 2.804000`, `FAIL`, exit 1 |
| Truncating division `N / 256` | `./bug_floor_div 255 0` | `numBlocks=0`; launch fails: `CUDA error on line 124: cudaGetLastError()` / `invalid argument`, exit 1 |
| No bounds guard | `./bug_no_guard 1000 0` | **Reports `PASS`, exit 0**: the out-of-bounds accesses are silent |
| No bounds guard | `compute-sanitizer --tool memcheck ./bug_no_guard 1000 0` | `Invalid __global__ read of size 4 bytes … by thread (232,0,0) in block (3,0,0) … 1 bytes after the nearest allocation … of size 4,000 bytes`; `ERROR SUMMARY: 25 errors` |

The missing guard passes the ordinary correctness test, because the
extra threads only touch memory just past the arrays and the results for
`i < N` are still correct. Compute Sanitizer is what catches it.

## Problem encountered and resolution

_TODO (student): describe one problem you hit and how you fixed it, in your own words._

## AI assistance disclosure

_TODO (student): review and edit._ Draft:

An AI coding assistant (Claude Code) was used for this lab.

- `Makefile` and `run_tests.sh` (build/test tooling) were AI-generated and are
  marked `AI-ASSISTED` in their headers.
- `vector_add.cu` was AI-generated from the handout's reference code and
  requirements, then reviewed and annotated with explanatory comments.
- The `experiments/` variants and the first draft of this README were
  AI-generated.

Verification: all programs were compiled and run on the HiPerGator B200 node
listed above, and every result in this README comes from those runs (`logs/`).
The kernel and launch formula match the handout's reference. Deliberately
broken versions were run to confirm that the correctness check and Compute
Sanitizer detect the failures they are meant to catch.
