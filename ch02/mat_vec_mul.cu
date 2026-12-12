//
// Created by JasonYan on 2026/12/11.
//

#include <iostream>
#include <ostream>
#include <vector>


__global__ void mat_vec_mul(const float* A, const float* B, float* C, const int M, const int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0;
        for (int col = 0; col < N; ++col) {
            sum += A[row * N + col] * B[col];
        }
        C[row] = sum;
    }
}

int main(int argc, char* argv[]) {
    const int M = 40;
    const int N = 30;
    const std::vector A(M * N, 1.0f);
    const std::vector X(N, 2.0f);
    std::vector B(M, 0.0f);

    float *d_a, *d_x, *d_b;

    cudaMalloc(&d_a, M * N * sizeof(float));
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_b, M * sizeof(float));

    cudaMemcpy(d_a, A.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, X.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;

    mat_vec_mul<<<grid_size, block_size>>>(d_a, d_x, d_b, M, N);

    cudaDeviceSynchronize();

    cudaMemcpy(B.data(), d_b, M * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_x);
    cudaFree(d_b);

    for (const auto& v : B)
        std::cout << v << " ";
    std::cout << std::endl;
}
