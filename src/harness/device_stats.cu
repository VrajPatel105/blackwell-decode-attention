#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int dev = 0;
    cudaGetDevice(&dev);

    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);

    printf("Device: %s\n", p.name);
    printf("multiProcessorCount:        %d\n", p.multiProcessorCount);
    printf("maxThreadsPerMultiProcessor:%d\n", p.maxThreadsPerMultiProcessor);
    printf("sharedMemPerMultiprocessor: %zu bytes\n", p.sharedMemPerMultiprocessor);
    printf("regsPerMultiprocessor:      %d\n", p.regsPerMultiprocessor);
    return 0;
}

// output 
// (venv) vraj@Vraj:/mnt/c/dev/projects/blackwell-decode-attention$ nvcc src/harness/device_stats.cu -o build/device_stats && ./build/device_stats
// Device: NVIDIA GeForce RTX 5080 Laptop GPU
// multiProcessorCount:        60
// maxThreadsPerMultiProcessor:1536
// sharedMemPerMultiprocessor: 102400 bytes
// regsPerMultiprocessor:      65536