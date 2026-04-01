#include<stdio.h>
#include<stdlib.h>
#include<cuda_runtime.h>

#define TILE 16

__global__ void fastMatmul(float* A,float* B, float* C,int N){
    int row = threadIdx.y + blockIdx.y * TILE;
    int col = threadIdx.x + blockIdx.x * TILE;

    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    float acc = 0.0f;

    for(int t=0;t < N/TILE; t++){
        int acol = t* TILE + threadIdx.x;
        int brow = t* TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row<N && acol<N) ? A[row*N+acol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (brow<N && col<N) ? B[brow*N+ col] : 0.0f;
        __syncthreads();

        for(int k=0;k<TILE;k++){
            acc += As[threadIdx.y][k]*Bs[k][threadIdx.x];
        }
        __syncthreads();

    }
    if(row<N && col<N){
        C[row*N+col] = acc;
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

    float* h_A = nullptr;
    float* h_B = nullptr;
    float* h_C = nullptr;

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

    dim3 block(TILE, TILE);        
    dim3 grid(N/TILE, N/TILE);     


    cudaEventRecord(start);
    fastMatmul<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf("Fastmatmul:      %6.3f ms\n", ms);
    
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    // for (int r = 0; r < N; r++) {
    //     for (int c = 0; c < N; c++)
    //         printf("%6.0f", h_C[r*N+c]);
    //     printf("\n");
    // }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFreeHost(h_A);cudaFreeHost(h_B);cudaFreeHost(h_C);
}