#include<stdio.h>
#include<cuda_runtime.h>

__global__ void printhello(){
    int tid = threadIdx.x;
    printf("Hello from threadid: %d\n",tid);
}


int main(){
    printhello<<<1,50>>>();
    
    cudaDeviceSynchronize();
    printf("\nHello this is the CPU");
    return 0;
}