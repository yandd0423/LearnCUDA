//
// Created by JasonYan on 2026/12/9.
//

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

#define CUDA_CHECK(call)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t err = (call);                                                                                      \
        if (err != cudaSuccess)                                                                                        \
        {                                                                                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));            \
            std::exit(EXIT_FAILURE);                                                                                   \
        }                                                                                                              \
    }                                                                                                                  \
    while (0)

constexpr int TILE_SIZE = 16;

// 计算 C (M x N) = A (M x K) * B (K x N)，行主序存储
__global__ void mat_mul_tiled_kernel(const float* a, const float* b, float* c, int M, int N, int K)
{
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];

    int col = blockIdx.x * TILE_SIZE + threadIdx.x; // C 的列号 [0, N)
    int row = blockIdx.y * TILE_SIZE + threadIdx.y; // C 的行号 [0, M)

    float acc = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t)
    {
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        // 载入 A 的当前子块：行由 row 决定，列随 t 推进
        if (row < M && a_col < K)
        {
            tile_a[threadIdx.y][threadIdx.x] = a[row * K + a_col];
        }
        else
        {
            tile_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 载入 B 的当前子块：行随 t 推进，列由 col 决定
        if (b_row < K && col < N)
        {
            tile_b[threadIdx.y][threadIdx.x] = b[b_row * N + col];
        }
        else
        {
            tile_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 等待块内所有线程完成 Shared Memory 写入，再开始局部乘累加
        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k)
        {
            acc += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }

        // 等待块内所有线程用完当前 tile，再进入下一轮覆盖 tile_a / tile_b
        __syncthreads();
    }

    if (row < M && col < N)
    {
        c[row * N + col] = acc;
    }
}

int main()
{
    constexpr int M = 512;
    constexpr int K = 1024;
    constexpr int N = 768;

    constexpr size_t size_a = static_cast<size_t>(M) * K;
    constexpr size_t size_b = static_cast<size_t>(K) * N;
    constexpr size_t size_c = static_cast<size_t>(M) * N;

    std::vector<float> h_a(size_a), h_b(size_b), h_c(size_c, 0.0f);
    for (size_t i = 0; i < size_a; ++i)
    {
        h_a[i] = static_cast<float>((i % 29) - 14) * 0.05f;
    }
    for (size_t i = 0; i < size_b; ++i)
    {
        h_b[i] = static_cast<float>((i % 31) - 15) * 0.05f;
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, size_a * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, size_b * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, size_c * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), size_a * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), size_b * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    mat_mul_tiled_kernel<<<grid_dim, block_dim>>>(d_a, d_b, d_c, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, size_c * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU 参考计算并检查最大绝对误差
    float max_abs_err = 0.0f;
    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                ref += h_a[m * K + k] * h_b[k * N + n];
            }
            float err = std::fabs(h_c[m * N + n] - ref);
            if (err > max_abs_err)
            {
                max_abs_err = err;
            }
        }
    }

    std::printf("MatMul (%d x %d) * (%d x %d) done. max_abs_err = %e\n", M, K, K, N, max_abs_err);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
