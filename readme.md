# CUDA BASIC GUIDE

Please go through the First chapter of [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) for information about the architecture, programming model and information about thread hierarchy.

There are different examples here which will help you understand the device code and basic commands commonly seen in cuda code.

To compile these codes use make, For example:
``` 
make hello_world
```
and you can clean your executable using:
```
make clean
```
---
For vector addition example the add vector length while running the executable:
```
./vector_additon n
```
here n is vector length value.


## Memory Coalescing

Memory coalescing is about how 32 threads in a warp access DRAM. When those 32 accesses land on consecutive addresses, the hardware fuses them into one wide transaction. When they're scattered or strided, it fires one transaction per thread a massive slowdown.

![coalesced](./assets/coalesced_vs_strided_access.svg)
*Claude Generated picture: Coalesced vs Strided memory access*

### Naive Matrix Multiplication
___
In Naive matrix multiplication threads make many global memory reads and half of them are calling to the same element again which gets the memory reads to $2N^3$ which is slow. 

![memory_reads](./assets/naive_matmul.svg)

### Tiled Matrix Multiplication
___
In naive matmul (tile=1), every element you load from global memory is multiplied once and immediately forgotten 1× reuse. With tile T, every element you load is shared among T threads in the same block and used T times in the inner dot-product loop before it gets evicted. So tile 16 gives you 16× reuse and tile 32 gives you 32× reuse. 

<img src="./assets/matmul_tiled.png" width="80%" />

<img src="./assets/matmul_tiled2.png" style="width: 80%;" />


Shared memory has roughly 10–20× higher bandwidth and ~20× lower latency than global memory. Tiled matmul loads each tile once from global memory, places it in shared memory, and then all arithmetic runs from shared memory. You pay the slow global memory cost once per tile, then enjoy fast shared memory for the rest of the phase.
