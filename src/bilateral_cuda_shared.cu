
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
#define SHARED_SIZE (BLOCK_SIZE + 2 * RADIUS)

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

/* Read the 8-bit binary PGM files used in this project. */
static int readPGM(const char *filename, unsigned char **image,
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
        fprintf(stderr, "Input must be a P5 PGM image.\n");
        fclose(fp);
        return 0;
    }

    int c;
    int values[3];

    for (int i = 0; i < 3; i++) {
        do {
            c = fgetc(fp);
            if (c == '#') {
                while (c != '\n' && c != EOF)
                    c = fgetc(fp);
            }
        } while (c != EOF && c <= ' ');

        if (c == EOF || ungetc(c, fp) == EOF ||
            fscanf(fp, "%d", &values[i]) != 1) {
            fprintf(stderr, "Invalid PGM header.\n");
            fclose(fp);
            return 0;
        }
    }

    *width = values[0];
    *height = values[1];
    maxval = values[2];

    /* Consume the single header separator after maxval. */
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

    if (*width <= 0 || *height <= 0 || maxval != 255) {
        fprintf(stderr, "Expected positive dimensions and maxval 255.\n");
        fclose(fp);
        return 0;
    }

    size_t count = (size_t)*width * (size_t)*height;
    *image = (unsigned char *)malloc(count);

    if (!*image) {
        fprintf(stderr, "Host memory allocation failed.\n");
        fclose(fp);
        return 0;
    }

    if (fread(*image, 1, count, fp) != count) {
        fprintf(stderr, "Could not read all image pixels.\n");
        free(*image);
        *image = NULL;
        fclose(fp);
        return 0;
    }

    fclose(fp);
    return 1;
}

static int writePGM(const char *filename,
                    const unsigned char *image,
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

/* Optimized bilateral filter using shared-memory tiling. */
__global__ void bilateralFilterShared(
    const unsigned char *input,
    unsigned char *output,
    int width,
    int height)
{
    __shared__ unsigned char tile[SHARED_SIZE][SHARED_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int baseX = blockIdx.x * BLOCK_SIZE;
    int baseY = blockIdx.y * BLOCK_SIZE;

    /*
       Threads cooperatively load the tile, including its halo.
       The tile is larger than the number of threads in the block,
       so some threads load more than one pixel.
    */
    for (int sy = ty; sy < SHARED_SIZE; sy += BLOCK_SIZE) {
        for (int sx = tx; sx < SHARED_SIZE; sx += BLOCK_SIZE) {
            int gx = baseX + sx - RADIUS;
            int gy = baseY + sy - RADIUS;

            if (gx >= 0 && gx < width &&
                gy >= 0 && gy < height) {
                tile[sy][sx] = input[gy * width + gx];
            } else {
                tile[sy][sx] = 0;
            }
        }
    }

    /* All tile values must be loaded before filtering begins. */
    __syncthreads();

    int x = baseX + tx;
    int y = baseY + ty;

    if (x >= width || y >= height)
        return;

    float center = (float)tile[ty + RADIUS][tx + RADIUS];
    float weightedSum = 0.0f;
    float weightSum = 0.0f;

    for (int dy = -RADIUS; dy <= RADIUS; dy++) {
        for (int dx = -RADIUS; dx <= RADIUS; dx++) {
            int nx = x + dx;
            int ny = y + dy;

            /* Ignore neighbors outside the actual image. */
            if (nx < 0 || nx >= width ||
                ny < 0 || ny >= height)
                continue;

            float neighbor =
                (float)tile[ty + RADIUS + dy]
                           [tx + RADIUS + dx];

            float distanceSquared =
                (float)(dx * dx + dy * dy);

            float difference = center - neighbor;

            float spatialWeight = expf(
                -distanceSquared /
                (2.0f * SIGMA_SPACE * SIGMA_SPACE));

            float rangeWeight = expf(
                -(difference * difference) /
                (2.0f * SIGMA_RANGE * SIGMA_RANGE));

            float weight = spatialWeight * rangeWeight;

            weightedSum += weight * neighbor;
            weightSum += weight;
        }
    }

    output[y * width + x] =
        (unsigned char)roundf(weightedSum / weightSum);
}

int main(int argc, char *argv[])
{
    if (argc != 3) {
        printf("Usage: bilateral_cuda_shared.exe input.pgm output.pgm\n");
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

    CUDA_CHECK(cudaMalloc((void **)&deviceInput, bytes));
    CUDA_CHECK(cudaMalloc((void **)&deviceOutput, bytes));

    CUDA_CHECK(cudaMemcpy(deviceInput, hostInput, bytes,
                          cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (height + BLOCK_SIZE - 1) / BLOCK_SIZE);

    /* Warm up the kernel before measuring it. */
    
    // Warm up the shared-memory kernel.
    bilateralFilterShared<<<grid, block>>>(
        deviceInput, deviceOutput, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Repeat the kernel for a more stable measurement.
    const int repetitions = 50;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repetitions; i++) {
        bilateralFilterShared<<<grid, block>>>(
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
        fprintf(stderr, "Failed to save output image.\n");
        return EXIT_FAILURE;
    }

    printf("Image: %d x %d\n", width, height);
    printf("Window: %d x %d\n", WINDOW_SIZE, WINDOW_SIZE);
    printf("Block size: %d x %d\n", BLOCK_SIZE, BLOCK_SIZE);
    printf("Shared tile: %d x %d pixels\n",
           SHARED_SIZE, SHARED_SIZE);
    printf("CUDA shared-memory kernel time: %.6f ms\n",
           kernelTimeMs);
    printf("Output saved to: %s\n", argv[2]);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(deviceInput));
    CUDA_CHECK(cudaFree(deviceOutput));

    free(hostInput);
    free(hostOutput);

    return EXIT_SUCCESS;
}
