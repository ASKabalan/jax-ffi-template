#include <cuda_runtime.h>

void add_element(float scaler, float *x, float *y, int n, cudaStream_t stream);
// Removed 'b' input
void complex_operation(double scalar, float *a, float *a_out, float *b_out, int n, int m, cudaStream_t stream);
void complex_operation_void_a(double scalar, float *a, float *b_out, int n, int m, cudaStream_t stream);