#include "gpu_ops.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>


__global__ void add_element_kernel(float scaler, float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] + scaler;
    }
    printf("Thread %d: x[%d] = %f, y[%d] = %f\n", threadIdx.x, i, x[i], i, y[i]);
}

void add_element(float scaler, float *x, float *y, int n, cudaStream_t stream) {
    int block_size = 4;
    int num_blocks = (n + block_size - 1) / block_size;
    add_element_kernel<<<num_blocks, block_size, 0, stream>>>(scaler, x, y, n);
    cudaDeviceSynchronize();
}

__global__ void complex_operation_kernel(double scalar, float *a, float *a_out, float *b_out, int n, int m) {
    int tid = threadIdx.x;
    
    // 1. Update A -> A_out
    for (int i = tid; i < n; i += blockDim.x) {
        a_out[i] = a[i] + (float)scalar;
    }
    
    __syncthreads(); 
    
    // 2. Compute Sum of A_out
    __shared__ float sum_val;
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += a_out[i];
        }
        sum_val = sum;
    }
    __syncthreads();
    
    // 3. Update B_out (b_out[i] = sum + i)
    float s = sum_val;
    for (int i = tid; i < m; i += blockDim.x) {
        b_out[i] = s + (float)i;
    }
}

void complex_operation(double scalar, float *a, float *a_out, float *b_out, int n, int m, cudaStream_t stream) {
    complex_operation_kernel<<<1, 256, 0, stream>>>(scalar, a, a_out, b_out, n, m);
}

// Void A implementation
__global__ void complex_operation_void_a_kernel(double scalar, float *a, float *b_out, int n, int m) {
    int tid = threadIdx.x;
    
    // 1. Update A IN-PLACE
    for (int i = tid; i < n; i += blockDim.x) {
        a[i] = a[i] + (float)scalar;
    }
    
    __syncthreads(); 
    
    // 2. Compute Sum of A (Modified)
    __shared__ float sum_val;
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += a[i];
        }
        sum_val = sum;
    }
    __syncthreads();
    
    // 3. Update B_out
    float s = sum_val;
    for (int i = tid; i < m; i += blockDim.x) {
        b_out[i] = s + (float)i;
    }
}

void complex_operation_void_a(double scalar, float *a, float *b_out, int n, int m, cudaStream_t stream) {
    complex_operation_void_a_kernel<<<1, 256, 0, stream>>>(scalar, a, b_out, n, m);
}