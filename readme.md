# 1D CUDA Convolution — CPU vs GPU (Global Memory vs Constant Memory)

This project demonstrates how to implement and benchmark a simple **1D sliding-window convolution** on CPU and GPU using CUDA.  
It compares three versions:

1. **CPU Convolution**
2. **GPU Convolution (Global Memory version)**
3. **GPU Convolution (Constant Memory optimized version)**

The goal is to show how CUDA memory choices affect performance.

---

## 📌 Key Symbols (in `main.cu`)

| Component              | Symbol                                    | Description                                         |
| ---------------------- | ----------------------------------------- | --------------------------------------------------- |
| CPU implementation     | `cpu_convolution`                         | Reference CPU version                               |
| GPU (global memory)    | `conv1d_global`                           | Uses kernel from global memory                      |
| GPU (constant memory)  | `conv1d_const`                            | Uses kernel from `__constant__` memory              |
| Constant memory symbol | `__constant__ float d_kernel_const[2048]` | Cached broadcast memory for the convolution kernel  |
| Entry point            | `main`                                    | Handles allocation, timing, and output verification |

---

## 🚀 Features

- Generates random input and convolution kernel.
- Measures time for:
  - CPU convolution (std::chrono)
  - GPU global-memory convolution (CUDA events)
  - GPU constant-memory convolution (CUDA events)
- Validates GPU results against CPU reference.
- Prints:
  - CPU time
  - GPU global-memory time
  - GPU constant-memory time
  - Maximum absolute error

---

## 🛠 Prerequisites

- **CUDA Toolkit** installed (`nvcc` available in PATH)
- **NVIDIA GPU** with CUDA capability
- Build environment:
  - **Windows**: “x64 Native Tools Command Prompt for VS”
  - **Linux** / **WSL** also fully supported

---

## 🏗 Build Instructions

### Windows (x64 Native Tools Command Prompt)

```bash
nvcc main.cu -o main.exe
```
