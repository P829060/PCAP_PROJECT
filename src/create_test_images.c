
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static unsigned char clamp_pixel(double value)
{
    if (value < 0.0) return 0;
    if (value > 255.0) return 255;
    return (unsigned char)round(value);
}

static int save_pgm(const char *filename,
                    const unsigned char *image,
                    int width, int height)
{
    FILE *fp = fopen(filename, "wb");

    if (fp == NULL) {
        perror(filename);
        return 0;
    }

    fprintf(fp, "P5\n%d %d\n255\n", width, height);

    size_t count = (size_t)width * height;
    int success = fwrite(image, 1, count, fp) == count;

    fclose(fp);
    return success;
}

/* Deterministic pseudo-random generator for reproducible noise. */
static unsigned int rng_state = 123456789u;

static unsigned int next_random(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

/* Box-Muller transform to generate approximately Gaussian noise. */
static double gaussian_noise(void)
{
    double u1 = ((next_random() >> 8) + 1.0) /
                (16777216.0 + 1.0);
    double u2 = (next_random() >> 8) / 16777216.0;

    return sqrt(-2.0 * log(u1)) *
           cos(6.283185307179586 * u2);
}

static void create_images(int width, int height)
{
    size_t count = (size_t)width * height;

    unsigned char *original =
        (unsigned char *)malloc(count);
    unsigned char *noisy =
        (unsigned char *)malloc(count);

    if (!original || !noisy) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(original);
        free(noisy);
        exit(EXIT_FAILURE);
    }

    rng_state = 123456789u;

    /* Create a clean synthetic image with regions and edges. */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double value = 35.0;

            if (x >= width / 4 && x < 3 * width / 4 &&
                y >= height / 4 && y < 3 * height / 4)
                value = 200.0;

            /* Add a smooth horizontal intensity gradient. */
            value += 15.0 * x / (double)width;

            original[(size_t)y * width + x] =
                clamp_pixel(value);
        }
    }

    /* Add Gaussian noise with standard deviation 20. */
    for (size_t i = 0; i < count; i++) {
        double value = original[i] +
                       20.0 * gaussian_noise();
        noisy[i] = clamp_pixel(value);
    }

    char original_path[128];
    char noisy_path[128];

    snprintf(original_path, sizeof(original_path),
             "images/original/clean_%dx%d.pgm",
             width, height);
    snprintf(noisy_path, sizeof(noisy_path),
             "images/noisy/noisy_%dx%d.pgm",
             width, height);

    if (!save_pgm(original_path, original, width, height) ||
        !save_pgm(noisy_path, noisy, width, height)) {
        fprintf(stderr, "Failed to save test images.\n");
        free(original);
        free(noisy);
        exit(EXIT_FAILURE);
    }

    printf("Created %dx%d clean and noisy images.\n",
           width, height);

    free(original);
    free(noisy);
}

int main(void)
{
    create_images(256, 256);
    create_images(512, 512);
    create_images(1024, 1024);

    printf("All test images created successfully.\n");
    return EXIT_SUCCESS;
}
