#include <iostream>
#include <vector>
#include <omp.h>
#include <cuda_runtime.h>
#include <cmath>

// Tamaño del vector: 1M de elementos (2^20)
#define N 1048576

// FASE 2: Kernel de CUDA para ejecución en GPU
__global__ void add_vectors_gpu(float *a, float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}

int main()
{
    size_t size = N * sizeof(float);

    // Host (CPU) memory
    std::vector<float> h_a(N, 1.0f);
    std::vector<float> h_b(N, 2.0f);
    std::vector<float> h_c_cpu(N, 0.0f);
    std::vector<float> h_c_gpu(N, 0.0f);

    // --- FASE 1: Versión CPU con OpenMP ---
    double start_cpu = omp_get_wtime();
#pragma omp parallel for
    for (int i = 0; i < N; i++)
    {
        h_c_cpu[i] = h_a[i] + h_b[i];
    }
    double end_cpu = omp_get_wtime();
    double time_cpu = end_cpu - start_cpu;

    // --- FASE 2: Versión GPU con CUDA ---
    float *d_a, *d_b, *d_c;
    double start_gpu = omp_get_wtime();

    // 1. Reserva de memoria en GPU
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    // 2. Transferencia de datos Host a Device
    cudaMemcpy(d_a, h_a.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), size, cudaMemcpyHostToDevice);

    // 3. Configuración y ejecución del kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    add_vectors_gpu<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);

    // 4. Transferencia de resultados Device a Host
    cudaMemcpy(h_c_gpu.data(), d_c, size, cudaMemcpyDeviceToHost);

    double end_gpu = omp_get_wtime();
    double time_gpu = end_gpu - start_gpu;

    // --- FASE 3: Verificación y Comparación ---
    bool success = true;
    for (int i = 0; i < N; i++)
    {
        if (fabs(h_c_gpu[i] - 3.0f) > 1e-5)
        {
            success = false;
            break;
        }
    }

    printf("Resultados (N = %d):\n", N);
    printf("Tiempo CPU (OpenMP): %f s\n", time_cpu);
    printf("Tiempo GPU (CUDA):   %f s\n", time_gpu);
    printf("Speedup:             %f x\n", time_cpu / time_gpu);
    printf("Verificacion:        %s\n", success ? "PASADA" : "FALLIDA");

    // Limpieza
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}