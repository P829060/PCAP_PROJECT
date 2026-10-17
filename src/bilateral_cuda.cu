
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#ifndef WINDOW_SIZE
#define WINDOW_SIZE 5
#endif
#define RADIUS (WINDOW_SIZE / 2)
#define SIGMA_SPACE 2.0f
#define SIGMA_RANGE 25.0f
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 16
#endif

// Check CUDA errors
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Read a simple 8-bit binary PGM (P5) image.
int readPGM(const char *filename, unsigned char **image,
            int *width, int *height)
{
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("Could not open input image");
        return 0;
    }

    char magic[3] = {0};
    int maxval;

    if (fscanf(fp, "%2s", magic) != 1 ||
        strcmp(magic, "P5") != 0) {
        fprintf(stderr, "Error: input must be a P5 PGM image.\n");
        fclose(fp);
        return 0;
    }

    // Skip whitespace and comments before each header value.
    int c;
    do {
        c = fgetc(fp);
        if (c == '#') {
            while (c != '\n' && c != EOF)
                c = fgetc(fp);
        }
    } while (c != EOF && c <= ' ');

    if (c == EOF || ungetc(c, fp) == EOF ||
        fscanf(fp, "%d", width) != 1) {
        fprintf(stderr, "Invalid PGM width.\n");
        fclose(fp);
        return 0;
    }

    do {
        c = fgetc(fp);
        if (c == '#') {
            while (c != '\n' && c != EOF)
                c = fgetc(fp);
        }
    } while (c != EOF && c <= ' ');

    if (c == EOF || ungetc(c, fp) == EOF ||
        fscanf(fp, "%d", height) != 1) {
        fprintf(stderr, "Invalid PGM height.\n");
        fclose(fp);
        return 0;
    }

    do {
        c = fgetc(fp);
        if (c == '#') {
            while (c != '\n' && c != EOF)
                c = fgetc(fp);
        }
    } while (c != EOF && c <= ' ');

    if (c == EOF || ungetc(c, fp) == EOF ||
        fscanf(fp, "%d", &maxval) != 1 ||
        *width <= 0 || *height <= 0 || maxval != 255) {
        fprintf(stderr, "Invalid PGM dimensions or maximum value.\n");
        fclose(fp);
        return 0;
    }

    // Consume the header separator after maxval.
    c = fgetc(fp);
    if (c == '\r') {
        int next = fgetc(fp);
        if (next != '\n' && next != EOF)
            ungetc(next, fp);
    } else if (c == EOF || c > ' ') {
        fprintf(stderr, "Invalid PGM header separator.\n");
        fclose(fp);
        return 0;
    }

    size_t count = (size_t)(*width) * (size_t)(*height);
    *image = (unsigned char *)malloc(count);
    if (!*image) {
        fprintf(stderr, "Host memory allocation failed.\n");
        fclose(fp);
        return 0;
    }

    if (fread(*image, 1, count, fp) != count) {
        fprintf(stderr, "Could not read all PGM pixels.\n");
        free(*image);
        *image = NULL;
        fclose(fp);
        return 0;
    }

    fclose(fp);
    return 1;
}

// Save an 8-bit binary PGM (P5) image.
int writePGM(const char *filename, const unsigned char *image,
             int width, int height)
{
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        perror("Could not open output image");
        return 0;
    }

    fprintf(fp, "P5\n%d %d\n255\n", width, height);

    size_t count = (size_t)width * (size_t)height;
    int ok = fwrite(image, 1, count, fp) == count;

    fclose(fp);
    return ok;
}

// One GPU thread computes one output pixel.
__global__ void bilateralFilter(
    const unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int centerIndex = y * width + x;
    float center = (float)input[centerIndex];

    float weightedSum = 0.0f;
    float weightSum = 0.0f;

    for (int dy = -RADIUS; dy <= RADIUS; dy++) {
        for (int dx = -RADIUS; dx <= RADIUS; dx++) {
            int nx = x + dx;
            int ny = y + dy;

            // Ignore neighbors outside the image.
            if (nx < 0 || nx >= width ||
                ny < 0 || ny >= height)
                continue;

            int neighborIndex = ny * width + nx;
            float neighbor = (float)input[neighborIndex];

            float distanceSquared =
                (float)(dx * dx + dy * dy);
            float intensityDifference = center - neighbor;

            float spatialWeight = expf(
                -distanceSquared /
                (2.0f * SIGMA_SPACE * SIGMA_SPACE));

            float rangeWeight = expf(
                -(intensityDifference * intensityDifference) /
                (2.0f * SIGMA_RANGE * SIGMA_RANGE));

            float weight = spatialWeight * rangeWeight;

            weightedSum += weight * neighbor;
            weightSum += weight;
        }
    }

    output[centerIndex] = (unsigned char)roundf(
        weightedSum / weightSum);
}

int main(int argc, char *argv[])
{
    if (argc != 3) {
        printf("Usage: bilateral_cuda.exe input.pgm output.pgm\n");
        return EXIT_FAILURE;
    }

    unsigned char *hostInput = NULL;
    unsigned char *hostOutput = NULL;
    unsigned char *deviceInput = NULL;
    unsigned char *deviceOutput = NULL;

    int width, height;

    if (!readPGM(argv[1], &hostInput, &width, &height))
        return EXIT_FAILURE;

    size_t bytes = (size_t)width * (size_t)height;

    hostOutput = (unsigned char *)malloc(bytes);
    if (!hostOutput) {
        fprintf(stderr, "Output memory allocation failed.\n");
        free(hostInput);
        return EXIT_FAILURE;
    }

    printf("Image: %d x %d\n", width, height);
    printf("Window: %d x %d\n", WINDOW_SIZE, WINDOW_SIZE);
    printf("Radius: %d\n", RADIUS);
    printf("Spatial sigma: %.2f\n", SIGMA_SPACE);
    printf("Range sigma: %.2f\n", SIGMA_RANGE);

    CUDA_CHECK(cudaMalloc((void **)&deviceInput, bytes));
    CUDA_CHECK(cudaMalloc((void **)&deviceOutput, bytes));

    CUDA_CHECK(cudaMemcpy(deviceInput, hostInput, bytes,
                          cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    printf("Block size: %d x %d\n", block.x, block.y);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    // Time the GPU kernel, excluding memory transfers.
    
    // Warm up the GPU kernel before timing.
    bilateralFilter<<<grid, block>>>(
        deviceInput, deviceOutput, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Repeat the kernel to obtain a more stable measurement.
    const int repetitions = 50;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repetitions; i++) {
        bilateralFilter<<<grid, block>>>(
            deviceInput, deviceOutput, width, height);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalTimeMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(
        &totalTimeMs, start, stop));

    float kernelTimeMs = totalTimeMs / repetitions;

    // Copy the final filtered image back to the CPU.
    CUDA_CHECK(cudaMemcpy(hostOutput, deviceOutput, bytes,
                          cudaMemcpyDeviceToHost));

    if (!writePGM(argv[2], hostOutput, width, height)) {
        fprintf(stderr, "Could not save output image.\n");
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(deviceInput));
        CUDA_CHECK(cudaFree(deviceOutput));
        free(hostInput);
        free(hostOutput);
        return EXIT_FAILURE;
    }

    printf("CUDA kernel time: %.6f ms\n", kernelTimeMs);
    printf("Output saved to: %s\n", argv[2]);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(deviceInput));
    CUDA_CHECK(cudaFree(deviceOutput));
    free(hostInput);
    free(hostOutput);

    return EXIT_SUCCESS;
}
