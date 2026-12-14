// Lab 1 — Correct GPU vector addition: z[i] = x[i] + y[i], 0 <= i < N.
//
// Usage: ./vector_add N [reps]
//   N     number of elements (positive integer)
//   reps  timing repetitions after warm-up (default 20; 0 = correctness only)
//
// Exit status: 0 = PASS, 1 = FAIL or CUDA error, 2 = bad arguments.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ---------------------------------------------------------------------------
// Error checking: report the failing call, its location, and the CUDA error.
// ---------------------------------------------------------------------------
inline void cuda_check(cudaError_t e, const char* call, const char* file, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s:%d\n  call: %s\n  error: %s (%s)\n",
                     file, line, call, cudaGetErrorName(e), cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

// ---------------------------------------------------------------------------
// CPU reference (the correctness oracle) and verification.
// ---------------------------------------------------------------------------
void vecadd_cpu(const float* x, const float* y, float* z, int N) {
    for (int i = 0; i < N; ++i) z[i] = x[i] + y[i];
}

// Compares every element. Written as !(diff <= tol) so that a NaN in the GPU
// output counts as a mismatch (any comparison with NaN is false).
bool verify(const float* got, const float* ref, int N, float tol) {
    for (int i = 0; i < N; ++i) {
        if (!(std::fabs(got[i] - ref[i]) <= tol)) {
            std::fprintf(stderr, "Mismatch at i=%d: got %.8f, expected %.8f\n",
                         i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// GPU kernel: one thread per output element, guarded against i >= N.
// ---------------------------------------------------------------------------
__global__ void vecadd_kernel(const float* x, const float* y, float* z, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    z[i] = x[i] + y[i];  // BUG: no bounds guard
}

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char** argv) {
    // --- Arguments ---------------------------------------------------------
    long long n_arg = (argc > 1) ? std::atoll(argv[1]) : 1000;
    int reps = (argc > 2) ? std::atoi(argv[2]) : 20;
    if (n_arg <= 0 || n_arg > 1'000'000'000LL || reps < 0) {
        std::fprintf(stderr, "usage: %s N [reps]   (1 <= N <= 1e9, reps >= 0)\n", argv[0]);
        return 2;
    }
    const int N = static_cast<int>(n_arg);
    const size_t bytes = size_t(N) * sizeof(float);

    const int threadsPerBlock = 256;
    const int numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;  // ceiling division

    // --- Host data ---------------------------------------------------------
    // Inputs vary with i so that an indexing bug (e.g. writing z[i] from
    // x[j]) produces a wrong value instead of an identical constant.
    std::vector<float> x(N), y(N), got(N), ref(N);
    for (int i = 0; i < N; ++i) {
        x[i] = 0.001f * float(i % 1000);
        y[i] = 0.5f + 0.002f * float(i % 777);
    }
    vecadd_cpu(x.data(), y.data(), ref.data(), N);

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("N=%d threadsPerBlock=%d numBlocks=%d\n", N, threadsPerBlock, numBlocks);

    // --- Correctness run: alloc -> H2D -> kernel -> check -> D2H -> verify --
    float *d_x = nullptr, *d_y = nullptr, *d_z = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_z, bytes));
    // Fill device output with 0xFF bytes (a NaN pattern) so that elements the
    // kernel fails to write are detected by verify().
    CUDA_CHECK(cudaMemset(d_z, 0xFF, bytes));

    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));

    vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
    CUDA_CHECK(cudaGetLastError());       // launch errors
    CUDA_CHECK(cudaDeviceSynchronize());  // execution errors

    CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));

    const bool pass = verify(got.data(), ref.data(), N, 1e-5f);
    std::printf("%s N=%d\n", pass ? "PASS" : "FAIL", N);

    // --- Timing (only after correctness passes) ----------------------------
    if (pass && reps > 0) {
        // Warm-up: a few untimed launches and copies.
        for (int w = 0; w < 3; ++w) {
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // (a) Kernel only: CUDA events around each launch.
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        double kernel_total = 0.0, kernel_min = 1e30;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(start));
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            kernel_total += ms;
            kernel_min = std::min(kernel_min, double(ms));
        }

        // (b) Complete GPU path: H2D(x,y) + kernel + sync + D2H(z), host timer.
        //     Excludes one-time setup (context creation, cudaMalloc).
        double e2e_total = 0.0, e2e_min = 1e30;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice));
            vecadd_kernel<<<numBlocks, threadsPerBlock>>>(d_x, d_y, d_z, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_z, bytes, cudaMemcpyDeviceToHost));
            double ms = ms_since(t0);
            e2e_total += ms;
            e2e_min = std::min(e2e_min, ms);
        }

        // (c) CPU baseline: sequential vecadd_cpu, host timer.
        std::vector<float> cpu_out(N);
        vecadd_cpu(x.data(), y.data(), cpu_out.data(), N);  // warm-up
        double cpu_total = 0.0, cpu_min = 1e30;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            vecadd_cpu(x.data(), y.data(), cpu_out.data(), N);
            double ms = ms_since(t0);
            cpu_total += ms;
            cpu_min = std::min(cpu_min, ms);
        }

        // Re-verify the output of the last timed GPU run.
        if (!verify(got.data(), ref.data(), N, 1e-5f)) {
            std::printf("FAIL (after timing) N=%d\n", N);
            return 1;
        }

        const double k_avg = kernel_total / reps, e_avg = e2e_total / reps,
                     c_avg = cpu_total / reps;
        std::printf("TIMING reps=%d (avg / min, ms)\n", reps);
        std::printf("  kernel only          : %10.4f / %10.4f\n", k_avg, kernel_min);
        std::printf("  GPU H2D+kernel+D2H   : %10.4f / %10.4f\n", e_avg, e2e_min);
        std::printf("  CPU sequential       : %10.4f / %10.4f\n", c_avg, cpu_min);
        std::printf("  speedup vs CPU (avg) : kernel-only %.2fx, with transfers %.2fx\n",
                    c_avg / k_avg, c_avg / e_avg);
        std::printf("  kernel bandwidth     : %.1f GB/s (3 x N x 4 bytes / avg kernel time)\n",
                    3.0 * double(bytes) / (k_avg * 1e6));

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));
    return pass ? 0 : 1;
}
