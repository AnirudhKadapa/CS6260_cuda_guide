#include<stdio.h>
#include<cuda_runtime.h>


__global__ void matMulNaive(float* A, float* B, float* C, int N) {

    int col = blockIdx.x * blockDim.x + threadIdx.x;  
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; k++)
            acc += A[row * N + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

void initArray(float* A, float* B, int N){
    for(int i=0;i<N*N;i++){
        A[i] = (float)i;
        B[i] = (float)i*2.0f;
    }
}

int main() {
    int N = 32;
    size_t bytes = N * N * sizeof(float);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;

    float* h_A = NULL;
    float* h_B = NULL;
    float* h_C = NULL;

    cudaMallocHost(&h_A,bytes);
    cudaMallocHost(&h_B,bytes);
    cudaMallocHost(&h_C,bytes);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    initArray(h_A,h_B,N);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);        
    dim3 grid((N+block.y-1)/block.y, (N+block.x-1)/block.x);     


    cudaEventRecord(start);
    matMulNaive<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("MMNaive:      %6.3f ms\n", ms);

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    // for (int r = 0; r < N; r++) {
    //     for (int c = 0; c < N; c++)
    //         printf("%6.0f", h_C[r*N+c]);
    //     printf("\n");
    // }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFreeHost(h_A);cudaFreeHost(h_B);cudaFreeHost(h_C);
}