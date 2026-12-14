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

NVIDIA B200, driver 580.178.04, CUDA 13.0 (V13.0.88), g++ 11.5.0, on HiPerGator.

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

`numBlocks = (N + 255) / 256` rounds up so every element gets a thread. Plain `N / 256` rounds down and skips the last elements (N = 1000 only gets 3 blocks, 768 threads). Rounding up can leave extra threads in the last block, so `if (i < N)` stops them from going past the end of the arrays. Without the guard the normal test still passed, but compute-sanitizer found out-of-bounds reads (`experiments/`).

## Problem encountered

Partway through the lab my GPU allocation got cancelled and I couldn't get back onto the node. Checking with `sacct` showed the job was `CANCELLED by 0`, meaning the system killed it after about an hour, not a time limit or anything I did. I requested a new allocation with `sbatch` and reconnected to it with `srun --jobid=<id> --overlap --pty bash -i`. Nothing was lost since my files are in my home directory, which every node shares, so I just rebuilt and reran the tests on the new node.

## AI use

I used an AI coding assistant (Claude Code). It wrote the Makefile and run_tests.sh (marked AI-ASSISTED in their headers), the broken test versions in `experiments/`, and the first version of vector_add.cu based on the handout's reference code, which was then simplified and re-commented (some by hand, some by asking the AI). It also wrote this README, including the results tables and formatting, which I then cut down. Everything was verified by compiling and running it on the HiPerGator B200 node above; all numbers here come from those runs.
