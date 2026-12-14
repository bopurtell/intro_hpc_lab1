// University of Florida
// Author: Bohdan Purtell
// Course: EEL4930, Intro to HPC / GPU Computing, Lab 1
// Module: "vector_add.cu"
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

// error checking: wraps a cuda call and exits on failure
// also prints the failing call and line (#call turns the code into a string)
// AI was used to help with this function since error macros seemed important for cuda stuff.
inline void cuda_check(cudaError_t e, const char* call, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error on line %d: %s\n  %s\n", line, call,
                     cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __LINE__)

// cpu reference, the "correct answer" the gpu is compared against
void vecadd_cpu(const float* x, const float* y, float* z, int N) {
    for (int i = 0; i < N; ++i) z[i] = x[i] + y[i];
}

// checks every element within a tolerance since floats can round differently on the gpu
bool verify(const float* got, const float* ref, int N, float tol) {
    for (int i = 0; i < N; ++i) {
        if (std::fabs(got[i] - ref[i]) > tol) {
            std::fprintf(stderr, "Mismatch at i=%d: got %f, expected %f\n", i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

// kernel: one thread per element
// global index = block number * block size + position in block
// eg thread 3 of block 2 -> 2*256 + 3 = 515
// i < N guard stops the extra threads in the last block from going out of bounds
__global__ void vecadd_kernel(const float* x, const float* y, float* z, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) z[i] = x[i] + y[i];
}

// ms since t0 for the CPU-side timings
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
    size_t bytes = size_t(N) * sizeof(float);  // size_t so big N doesnt overflow

    // ceiling division so all N elements get a thread
    // plain N / 256 rounds down, e.g. N = 1000 -> 3 blocks and the last 232 elements are skipped
    const int threadsPerBlock = 256;
    const int numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    // inputs vary with i so a wrong index gives a wrong answer
    // (with the handout's x = 1, y = 2 every answer is 3 and indexing bugs would still pass)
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

    // correctness run: allocate -> copy in -> launch -> copy out -> verify
    float *d_x, *d_y, *d_z;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));

    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));

    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    // launches dont return an error so check separately
    // getlasterror catches bad launches, synchronize waits and catches errors during the run
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));

    bool pass = verify(got.data(), ref.data(), N, 1e-5f);
    std::printf("%s N=%d\n", pass ? "PASS" : "FAIL", N);

    // timing, only if the result is correct
    if (pass && reps > 0) {
        // warm-up since the first launch has startup costs
        for (int w = 0; w < 3; ++w)
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        // kernel only, cuda events since the launch returns before the kernel finishes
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

        // full gpu path: copy in + kernel + copy out (not counting cudaMalloc)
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

        // cpu baseline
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

    // cleanup
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    return pass ? 0 : 1;
}
