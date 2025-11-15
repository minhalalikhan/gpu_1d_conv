#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define CHECK_CUDA(err) if(err != cudaSuccess){ \
    std::cerr << "CUDA Error: " << cudaGetErrorString(err) << "\n"; exit(1); }

// ===========================================================
//               CPU Convolution (Timing Included)
// ===========================================================

void cpu_convolution(const float* input, const float* kernel, float* output,
                     int input_size, int kernel_size)
{
    int out_size = input_size - kernel_size + 1;

    for (int i = 0; i < out_size; i++)
    {
        float sum = 0;
        for (int j = 0; j < kernel_size; j++)
            sum += input[i + j] * kernel[j];

        output[i] = sum;
    }
}

// ===========================================================
//          ORIGINAL GPU KERNEL (Uses Global Memory)
// ===========================================================

__global__ void conv1d_global(const float* input, const float* kernel,
                              float* output, int input_size, int kernel_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i + kernel_size <= input_size)
    {
        float sum = 0;
        for (int j = 0; j < kernel_size; j++)
            sum += input[i + j] * kernel[j];

        output[i] = sum;
    }
}

// ===========================================================
//         CONSTANT MEMORY VERSION GPU KERNEL
// ===========================================================

__constant__ float d_kernel_const[2048];   // supports kernels up to 2048

__global__ void conv1d_const(const float* input, float* output,
                             int input_size, int kernel_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i + kernel_size <= input_size)
    {
        float sum = 0;
        #pragma unroll
        for (int j = 0; j < kernel_size; j++)
            sum += input[i + j] * d_kernel_const[j];  // FAST broadcasted read

        output[i] = sum;
    }
}

// ===========================================================
//                           MAIN
// ===========================================================

int main()
{
    int input_size = 1 << 20;   // 1 million
    int kernel_size = 7;
    int output_size = input_size - kernel_size + 1;

    std::vector<float> h_input(input_size);
    std::vector<float> h_kernel(kernel_size);
    std::vector<float> h_cpu(output_size);
    std::vector<float> h_gpu_global(output_size);
    std::vector<float> h_gpu_const(output_size);

    // Fill input with random values
    for (int i = 0; i < input_size; i++)
        h_input[i] = (rand() % 100) / 100.0f;
    for (int i = 0; i < kernel_size; i++)
        h_kernel[i] = (rand() % 10) / 10.0f;

    // -----------------------------------------------
    // CPU Convolution
    // -----------------------------------------------
    auto t1 = std::chrono::high_resolution_clock::now();

    cpu_convolution(h_input.data(), h_kernel.data(), h_cpu.data(),
                    input_size, kernel_size);

    auto t2 = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(t2 - t1).count();


    // Allocate GPU memory
    float *d_input, *d_kernel, *d_output;

    CHECK_CUDA(cudaMalloc(&d_input, input_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, output_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kernel, kernel_size * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(),
                          input_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kernel, h_kernel.data(),
                          kernel_size * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (output_size + threads - 1) / threads;

    // CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // -----------------------------------------------
    // GPU ORIGINAL KERNEL (GLOBAL MEMORY)
    // -----------------------------------------------

    cudaEventRecord(start);
    conv1d_global<<<blocks, threads>>>(d_input, d_kernel, d_output,
                                       input_size, kernel_size);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time_global;
    cudaEventElapsedTime(&gpu_time_global, start, stop);

    CHECK_CUDA(cudaMemcpy(h_gpu_global.data(), d_output,
                          output_size * sizeof(float), cudaMemcpyDeviceToHost));


    // -----------------------------------------------
    // GPU CONSTANT MEMORY KERNEL
    // -----------------------------------------------

    // Copy kernel to CONSTANT memory
    CHECK_CUDA(cudaMemcpyToSymbol(d_kernel_const, h_kernel.data(),
                                  kernel_size * sizeof(float)));

    cudaEventRecord(start);
    conv1d_const<<<blocks, threads>>>(d_input, d_output,
                                      input_size, kernel_size);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time_const;
    cudaEventElapsedTime(&gpu_time_const, start, stop);

    CHECK_CUDA(cudaMemcpy(h_gpu_const.data(), d_output,
                          output_size * sizeof(float), cudaMemcpyDeviceToHost));


    // -----------------------------------------------
    //                PRINT RESULTS
    // -----------------------------------------------

    std::cout << "CPU time:               " << cpu_time << " ms\n";
    std::cout << "GPU (global mem) time:  " << gpu_time_global << " ms\n";
    std::cout << "GPU (constant mem) time:" << gpu_time_const << " ms\n";

    // Verify correctness
    float max_diff = 0;
    for (int i = 0; i < output_size; i++)
        max_diff = std::max(max_diff, fabs(h_cpu[i] - h_gpu_const[i]));

    std::cout << "Max difference GPU vs CPU: " << max_diff << "\n";

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    return 0;
}
