
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifndef WINDOW_SIZE
#define WINDOW_SIZE 5
#endif
#define RADIUS (WINDOW_SIZE / 2)

#define SIGMA_SPACE 2.0
#define SIGMA_RANGE 25.0

typedef struct {
    int width;
    int height;
    unsigned char *pixels;
} Image;

/* Read a binary PGM (P5), 8-bit grayscale image. */
int readPGM(const char *filename, Image *img)
{
    FILE *file = fopen(filename, "rb");

    if (file == NULL) {
        printf("Error: Cannot open input image: %s\n", filename);
        return 0;
    }

    char magic[3];
    int maxValue;

    if (fscanf(file, "%2s", magic) != 1 ||
        magic[0] != 'P' || magic[1] != '5') {
        printf("Error: Input must be a binary PGM (P5) image.\n");
        fclose(file);
        return 0;
    }

    /* Skip whitespace and comments in the header. */
    int ch;
    do {
        ch = fgetc(file);

        if (ch == '#') {
            while ((ch = fgetc(file)) != '\n' && ch != EOF) {
            }
        }
    } while (ch != EOF && ch <= ' ');

    if (ch == EOF || ungetc(ch, file) == EOF ||
        fscanf(file, "%d %d %d", &img->width,
               &img->height, &maxValue) != 3) {
        printf("Error: Invalid PGM header.\n");
        fclose(file);
        return 0;
    }

    /*
       Consume the single whitespace separator after maxValue.
       Do not skip arbitrary whitespace here: the first pixel
       byte is allowed to have any value, including whitespace.
    */
    ch = fgetc(file);
    if (ch == EOF || ch > ' ') {
        printf("Error: Invalid PGM header separator.\n");
        fclose(file);
        return 0;
    }

    if (img->width <= 0 || img->height <= 0 || maxValue != 255) {
        printf("Error: Expected positive dimensions and maxValue 255.\n");
        fclose(file);
        return 0;
    }

    size_t count = (size_t)img->width * img->height;

    img->pixels = malloc(count);
    if (img->pixels == NULL) {
        printf("Error: Image allocation failed.\n");
        fclose(file);
        return 0;
    }

    if (fread(img->pixels, 1, count, file) != count) {
        printf("Error: Incomplete PGM pixel data.\n");
        free(img->pixels);
        img->pixels = NULL;
        fclose(file);
        return 0;
    }

    fclose(file);
    return 1;
}

/* Write an 8-bit grayscale image as binary PGM (P5). */
int writePGM(const char *filename, const Image *img)
{
    FILE *file = fopen(filename, "wb");

    if (file == NULL) {
        printf("Error: Cannot create output image: %s\n", filename);
        return 0;
    }

    fprintf(file, "P5\n%d %d\n255\n", img->width, img->height);

    size_t count = (size_t)img->width * img->height;
    int ok = fwrite(img->pixels, 1, count, file) == count;

    fclose(file);
    return ok;
}

/* Apply the sequential bilateral filter. */
void bilateralFilter(const Image *input, Image *output)
{
    int width = input->width;
    int height = input->height;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            double weightedSum = 0.0;
            double weightSum = 0.0;

            int centerIndex = y * width + x;
            double centerValue = input->pixels[centerIndex];

            for (int dy = -RADIUS; dy <= RADIUS; dy++) {
                for (int dx = -RADIUS; dx <= RADIUS; dx++) {

                    int nx = x + dx;
                    int ny = y + dy;

                    /* Ignore neighbors outside the image. */
                    if (nx < 0 || nx >= width ||
                        ny < 0 || ny >= height) {
                        continue;
                    }

                    int neighborIndex = ny * width + nx;
                    double neighborValue = input->pixels[neighborIndex];

                    double distanceSquared =
                        (double)dx * dx + (double)dy * dy;

                    double intensityDifference =
                        centerValue - neighborValue;

                    double spatialWeight = exp(
                        -distanceSquared /
                        (2.0 * SIGMA_SPACE * SIGMA_SPACE)
                    );

                    double rangeWeight = exp(
                        -(intensityDifference * intensityDifference) /
                        (2.0 * SIGMA_RANGE * SIGMA_RANGE)
                    );

                    double weight = spatialWeight * rangeWeight;

                    weightedSum += weight * neighborValue;
                    weightSum += weight;
                }
            }

            double result = weightedSum / weightSum;

            /* Round and clamp to the valid 8-bit range. */
            int value = (int)round(result);

            if (value < 0) value = 0;
            if (value > 255) value = 255;

            output->pixels[centerIndex] = (unsigned char)value;
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc != 3) {
        printf("Usage: bilateral_cpu.exe input.pgm output.pgm\n");
        return 1;
    }

    Image input = {0, 0, NULL};
    Image output = {0, 0, NULL};

    if (!readPGM(argv[1], &input)) {
        return 1;
    }

    output.width = input.width;
    output.height = input.height;

    size_t count = (size_t)input.width * input.height;
    output.pixels = malloc(count);

    if (output.pixels == NULL) {
        printf("Error: Output allocation failed.\n");
        free(input.pixels);
        return 1;
    }

    clock_t start = clock();

    bilateralFilter(&input, &output);

    clock_t end = clock();

    double elapsedMs =
        1000.0 * (double)(end - start) / CLOCKS_PER_SEC;

    if (!writePGM(argv[2], &output)) {
        free(input.pixels);
        free(output.pixels);
        return 1;
    }

    printf("Image: %d x %d\n", input.width, input.height);
    printf("Window: %d x %d\n", WINDOW_SIZE, WINDOW_SIZE);
    printf("Radius: %d\n", RADIUS);
    printf("Spatial sigma: %.2f\n", SIGMA_SPACE);
    printf("Range sigma: %.2f\n", SIGMA_RANGE);
    printf("CPU filtering time: %.3f ms\n", elapsedMs);
    printf("Output saved to: %s\n", argv[2]);

    free(input.pixels);
    free(output.pixels);

    return 0;
}
