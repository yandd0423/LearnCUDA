cmake_minimum_required(VERSION 3.28)
set(CMAKE_CUDA_ARCHITECTURES 89)
project(cuda_starter LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)


add_executable(vec_add main.cu)

add_subdirectory(ch01)
add_subdirectory(ch02)
