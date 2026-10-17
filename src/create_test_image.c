
#include <stdio.h>

int main(void)
{
    FILE *file = fopen("images/original/test.pgm", "wb");

    if (file == NULL) {
        printf("Cannot create test image. Check the project directory.\n");
        return 1;
    }

    /* 8 x 8 grayscale image with a dark and bright region. */
    unsigned char pixels[8][8] = {
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230},
        {20,20,20,20,230,230,230,230}
    };

    fprintf(file, "P5\n8 8\n255\n");
    fwrite(pixels, sizeof(unsigned char), 64, file);

    fclose(file);

    printf("Test image created successfully.\n");
    return 0;
}
