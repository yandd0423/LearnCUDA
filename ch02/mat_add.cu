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

// 行主序二维矩阵加法：元素 (row, col) 位于 index = row * cols + col
__global__ void mat_add_kernel(const float* a, const float* b, float* c, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols)
    {
        int idx = row * cols + col;
        c[idx] = a[idx] + b[idx];
    }
}

int main()
{
    constexpr int rows = 1024;
    constexpr int cols = 2048;
    constexpr size_t num_elems = static_cast<size_t>(rows) * cols;
    constexpr size_t bytes = num_elems * sizeof(float);

    std::vector<float> h_a(num_elems), h_b(num_elems), h_c(num_elems, 0.0f);
    for (size_t i = 0; i < num_elems; ++i)
    {
        h_a[i] = static_cast<float>(i % 100) * 0.5f;
        h_b[i] = static_cast<float>((i * 3) % 100) * 0.25f;
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    // blockDim.x 对应列（连续内存访问方向），有利于 Global Memory 合并访存
    dim3 block_dim(32, 8);
    dim3 grid_dim((cols + block_dim.x - 1) / block_dim.x, (rows + block_dim.y - 1) / block_dim.y);

    mat_add_kernel<<<grid_dim, block_dim>>>(d_a, d_b, d_c, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 与 CPU 参考结果对比，检查最大绝对误差
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < num_elems; ++i)
    {
        float expected = h_a[i] + h_b[i];
        float err = std::fabs(h_c[i] - expected);
        if (err > max_abs_err)
        {
            max_abs_err = err;
        }
    }
    std::printf("Matrix (%d x %d) add done. max_abs_err = %e\n", rows, cols, max_abs_err);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
