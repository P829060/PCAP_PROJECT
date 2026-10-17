# CUDA-Accelerated Bilateral Image Filtering for Efficient Image Denoising

## Overview

This project implements bilateral image filtering for grayscale image denoising using a sequential CPU implementation and two CUDA-based GPU implementations.

Bilateral filtering reduces image noise while attempting to preserve edges. It considers both spatial distance between pixels and intensity differences when calculating the weighted average for each output pixel.

## Objectives

- Implement bilateral filtering on the CPU as a reference implementation.
- Parallelize the filtering operation using CUDA.
- Implement a basic CUDA kernel and a shared-memory optimized kernel.
- Compare output correctness, image quality, and execution performance.
- Evaluate the implementations using PSNR, SSIM, and execution-time measurements.

## Implementations

- **CPU:** Sequential reference implementation in C.
- **Basic CUDA:** One CUDA thread processes each output pixel.
- **Shared-memory CUDA:** Uses tiled shared memory and halo pixels to reuse neighboring image data.
- **Double-precision variants:** Used for the correctness and performance comparisons in the current experiments.

## Technologies

- C and CUDA C/C++
- NVIDIA CUDA Toolkit
- Python
- NumPy and Pillow
- PSNR and SSIM image-quality metrics

## Test Images

Synthetic grayscale test images are generated at three resolutions:

- 256 × 256
- 512 × 512
- 1024 × 1024

The test images include a dark background, a bright central region, a gradient, and added noise. Clean reference images are used to evaluate denoising quality.

## Preliminary Results

For the 1024 × 1024 test image with a 5 × 5 filter window:

| Implementation | Execution time |
|---|---:|
| Sequential CPU | 460 ms |
| Basic CUDA kernel | 16.284 ms |
| Shared-memory CUDA kernel | 15.508 ms |
| Basic CUDA pipeline | 18.441 ms |
| Shared-memory CUDA pipeline | 17.646 ms |

The full pipeline measurements include GPU memory allocation, host-to-device transfer, kernel execution, synchronization, device-to-host transfer, and deallocation. File I/O is excluded.

The shared-memory implementation achieved approximately **26.07× speedup** over the CPU reference when comparing the measured pipeline times.

The CPU and both double-precision CUDA implementations produced exactly matching output pixels for all three tested image resolutions under the current configuration.

### Image Quality

For the 1024 × 1024 test image:

- PSNR improved from approximately 22.23 dB for the noisy input to 28.44 dB after filtering.
- SSIM increased from approximately 0.147 for the noisy input to 0.427 after filtering.

These are preliminary measurements. The SSIM implementation and additional filter-parameter configurations still require further validation.

## Project Structure

- `src/` — C and CUDA implementations and test-image generator
- `images/original/` — Clean reference images
- `images/noisy/` — Noisy input images
- `images/output/` — Filtered outputs and comparison images
- `results/` — Image-quality and performance results
- `graphs/` — Performance and quality graphs
- `report/` — Project documentation
- `check_correctness.py` — Compares CPU and CUDA output images
- `calculate_quality_metrics.py` — Calculates PSNR and SSIM
- `check_noise_reduction.py` — Evaluates noise reduction
- `prepare_demo_images.py` — Creates a visual comparison image

## Requirements

- Windows with an NVIDIA GPU
- NVIDIA CUDA Toolkit and a compatible C/C++ compiler
- Python
- NumPy and Pillow

## Running the Experiments

Run the Python validation scripts from the project root:

```bash
python check_correctness.py
python calculate_quality_metrics.py
python check_noise_reduction.py
python prepare_demo_images.py
```

The C and CUDA source files must be compiled using a compatible compiler and CUDA Toolkit configuration. Compilation commands may need to be adjusted for the local environment.

## Current Status

The CPU and CUDA implementations, output-correctness checks, preliminary quality measurements, and initial performance comparisons are complete for the tested configurations. Further parameter-sensitivity experiments, metric validation, and final documentation remain part of the project work.

## Author

Prateek, Dhrithi and Sameeksha
