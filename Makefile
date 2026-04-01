CC = nvcc
TARGETS = hello_world vector_addition naive_matmul tile_matmul p_reduction

all: $(TARGETS)

%: %.cu
	$(CC) $< -o $@

clean:
	rm -f $(TARGETS)