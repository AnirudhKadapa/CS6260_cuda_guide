#include<stdio.h>
#include<cuda_runtime.h>

__global__ void vector_add(float* A, float* B, float* C, int vec_length){
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	
	if(tid< vec_length){
		C[tid] = A[tid] + B[tid];
	}
}

void initArray(float* A, float* B, int vec_length){
	for(int i=0;i<vec_length;i++){
		A[i]=(float)i;
		B[i]=(float)i*2.0f;
	}
}

int main(int argc, char* argv[]){
	int vector_length = atoi(argv[1]);
	size_t bytes = vector_length*sizeof(float);
	float* A = NULL;
	float* B = NULL;
	float* C = NULL;
	
	cudaMallocHost(&A,bytes);
	cudaMallocHost(&B,bytes);
	cudaMallocHost(&C,bytes);

	initArray(A,B,vector_length);
	
	float* devA = nullptr;
	float* devB = nullptr;
	float* devC = nullptr;
	
	cudaMalloc(&devA,bytes);
	cudaMalloc(&devB,bytes);
	cudaMalloc(&devC,bytes);

	cudaMemcpy(devA,A,bytes,cudaMemcpyHostToDevice);
	cudaMemcpy(devB,B,bytes,cudaMemcpyHostToDevice);
	
	int block_size = 256;
	int grid_size = (vector_length+block_size-1)/block_size;
	
	vector_add<<<grid_size,block_size>>>(devA,devB,devC,vector_length);
	cudaDeviceSynchronize();
	
	cudaMemcpy(C,devC,bytes,cudaMemcpyDeviceToHost);

    for(int i=0;i<vector_length;i++){
		printf("%.3f + %.3f = %.3f\n",A[i],B[i],C[i]);
	}
	
	cudaFree(devA);
	cudaFree(devB);
	cudaFree(devC);
	cudaFreeHost(A);
	cudaFreeHost(B);
	cudaFreeHost(C);
}
