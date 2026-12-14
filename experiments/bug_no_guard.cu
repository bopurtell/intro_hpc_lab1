// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 1
// Module: "vector_add.cu"
// Single-precision GPU vector addition, z[i] = x[i] + y[i] for 0 <= i < N, with one thread
//   per element. Every GPU result is checked against a sequential CPU reference [vecadd_cpu];
//   timing of the kernel alone and of the full copy-in/kernel/copy-out path is reported only
//   after that check passes.
//
// Usage: ./vector_add N [reps]
//   N     number of elements
//   reps  number of timed repetitions (default 20, 0 = skip timing)

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Error checking
// Every CUDA call returns an error code, and nothing stops the program if you
// ignore it. CUDA_CHECK wraps a call and exits on failure. The handout's
// version only printed the error string; this one also prints the call that
// failed and the line it was on (#call turns the code into a string).
inline void cuda_check(cudaError_t e, const char* call, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error on line %d: %s\n  %s\n", line, call,
                     cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __LINE__)

// CPU reference
// The plain sequential version. Its output is the "correct answer" the GPU
// gets compared against.
void vecadd_cpu(const float* x, const float* y, float* z, int N) {
    for (int i = 0; i < N; ++i) z[i] = x[i] + y[i];
}

// Compares every element within a tolerance (floats can round slightly
// differently on the GPU, so exact == isn't used). Prints the first mismatch.
bool verify(const float* got, const float* ref, int N, float tol) {
    for (int i = 0; i < N; ++i) {
        if (std::fabs(got[i] - ref[i]) > tol) {
            std::fprintf(stderr, "Mismatch at i=%d: got %f, expected %f\n", i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

// Kernel
// Each thread computes one element. The thread's global index is
//   i = blockIdx.x * blockDim.x + threadIdx.x
// where threadIdx.x is its position in the block, blockIdx.x is which block
// it's in, and blockDim.x is the block size (256). e.g. thread 3 of block 2
// gets i = 2*256 + 3 = 515.
//
// The if (i < N) guard is needed because the block count is rounded up, so
// the last block can have threads past the end of the arrays. Without it
// those threads read/write out of bounds (see experiments/bug_no_guard.cu).
__global__ void vecadd_kernel(const float* x, const float* y, float* z, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    z[i] = x[i] + y[i];  // BUG: no bounds guard
}

// Milliseconds since t0, for the CPU-side timings.
double ms_since(std::chrono::steady_clock::time_point t0) {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - t0).count();
}

int main(int argc, char** argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : 1000;
    int reps = (argc > 2) ? std::atoi(argv[2]) : 20;
    if (N <= 0) {
        std::fprintf(stderr, "usage: %s N [reps]  (N must be positive)\n", argv[0]);
        return 1;
    }
    size_t bytes = size_t(N) * sizeof(float);  // size_t so big N doesn't overflow

    // Launch configuration
    // Ceiling division so there are enough blocks to cover all N elements.
    // Plain N / 256 rounds down: N = 1000 gives 3 blocks (768 threads) and
    // the last 232 elements never get computed; N = 255 gives 0 blocks.
    const int threadsPerBlock = 256;
    const int numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    // Input data
    // The handout uses x = 1 and y = 2 everywhere, but then every answer is 3
    // and a kernel using the wrong index would still pass. Making the values
    // depend on i catches that. The % keeps the numbers small.
    std::vector<float> x(N), y(N), got(N), ref(N);
    for (int i = 0; i < N; ++i) {
        x[i] = 0.001f * (i % 1000);
        y[i] = 0.5f + 0.002f * (i % 777);
    }
    vecadd_cpu(x.data(), y.data(), ref.data(), N);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    std::printf("N=%d threadsPerBlock=%d numBlocks=%d\n", N, threadsPerBlock, numBlocks);

    // Correctness run: allocate -> copy in -> launch -> copy out -> verify
    // d_ pointers are in GPU memory, which is separate from CPU memory;
    // cudaMemcpy is how data moves between the two.
    float *d_x, *d_y, *d_z;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));

    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));

    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    // A kernel launch doesn't return an error code, so check separately:
    // cudaGetLastError catches a bad launch (e.g. 0 blocks), and
    // cudaDeviceSynchronize waits for the kernel to finish (launches are
    // asynchronous) and catches errors that happen while it runs.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));

    bool pass = verify(got.data(), ref.data(), N, 1e-5f);
    std::printf("%s N=%d\n", pass ? "PASS" : "FAIL", N);

    // Timing (only once the result is correct)
    if (pass && reps > 0) {
        // Warm-up: the first launch has one-time startup costs.
        for (int w = 0; w < 3; ++w)
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        // (a) Kernel only, timed with CUDA events. A CPU timer wouldn't work
        // here because the launch returns before the kernel is done.
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        float kernel_total = 0;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(start));
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            kernel_total += ms;
        }

        // (b) Complete GPU path: copy x and y in, run the kernel, copy z back.
        // Doesn't include cudaMalloc / CUDA startup, which only happen once.
        double gpu_total = 0;
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));
            gpu_total += ms_since(t0);
        }

        // (c) CPU baseline: the sequential loop.
        double cpu_total = 0;
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            vecadd_cpu(x.data(), y.data(), ref.data(), N);
            cpu_total += ms_since(t0);
        }

        double kernel_avg = kernel_total / reps;
        double gpu_avg = gpu_total / reps;
        double cpu_avg = cpu_total / reps;
        std::printf("Average over %d runs:\n", reps);
        std::printf("  kernel only:          %.4f ms\n", kernel_avg);
        std::printf("  GPU with transfers:   %.4f ms\n", gpu_avg);
        std::printf("  CPU sequential:       %.4f ms\n", cpu_avg);
        std::printf("  speedup (kernel only):    %.2fx\n", cpu_avg / kernel_avg);
        std::printf("  speedup (with transfers): %.2fx\n", cpu_avg / gpu_avg);

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    return pass ? 0 : 1;
}
