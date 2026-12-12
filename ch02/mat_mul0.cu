//
// Created by JasonYan on 2026/12/10.
//


#include <iostream>
#include <vector>
constexpr int M = 5;
constexpr int N = 100;

static void print(const float* data, const int Rows, const int Cols) {
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Cols; ++j)
            std::cout << data[i * Cols + j] << " ";
        std::cout << std::endl;
    }
}


int main(int argc, char* argv[]) {
    std::vector<float> A(M * N, 0.0f);
    float d = 0.1;
    for (auto& v : A) {
        v += d;
        d += 0.1;
    }

    // B = transpose A
    std::vector<float> B(M * N, 0.0f);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            B[i + j * M] = A[i * N + j];

    std::vector<float> C(M * M, 0.0f);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j)
            for (int k = 0; k < N; ++k)
                C[i * M + j] += A[i * N + k] * B[k * M + j];


    print(C.data(), M, M);
}
