//
// Created by JasonYan on 2026/12/12.
//


__global__ void layer_norm(const float* A, const float* B, const int rows, const int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows) {
        extern __shared__ float shared[];
        float *row_data = shared;
    }
}
