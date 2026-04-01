#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 8
#define THREADS 8

__global__ void reduceSum(float* d_in, float* d_out) {
    __shared__ float sdata[THREADS];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = d_in[i];
    __syncthreads();

   for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        __syncthreads();
    }

   if (tid == 0) {
        d_out[blockIdx.x] = sdata[0];
    }
}

int main() {
    float h_in[N];
    float h_out[2];   
    float final_sum = 0.0f;

    for (int i = 0; i < N; i++) {
        h_in[i] = i + 1;
    }

    float *d_in, *d_out;
    cudaMalloc((void**)&d_in, N * sizeof(float));
    cudaMalloc((void**)&d_out, 2 * sizeof(float));

    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    reduceSum<<<2, THREADS>>>(d_in, d_out);

    cudaMemcpy(h_out, d_out, 2 * sizeof(float), cudaMemcpyDeviceToHost);

    final_sum = h_out[0] + h_out[1];

    printf("Block sums: %f %f\n", h_out[0], h_out[1]);
    printf("Final sum: %f\n", final_sum);

    cudaFree(d_in);
    cudaFree(d_out);

    return 0;
}