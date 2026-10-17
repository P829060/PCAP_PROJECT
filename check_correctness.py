from PIL import Image
import numpy as np

sizes = [256, 512, 1024]
variants = ["basic_double", "shared_double"]

for size in sizes:
    cpu_path = f"images/output/cpu_{size}.pgm"
    cpu = np.array(Image.open(cpu_path))

    for variant in variants:
        cuda_path = f"images/output/{variant}_{size}.pgm"
        cuda = np.array(Image.open(cuda_path))

        difference = np.abs(
            cpu.astype(np.int16) - cuda.astype(np.int16)
        )

        print(
            f"{size}x{size} | {variant}: "
            f"exact={np.array_equal(cpu, cuda)}, "
            f"different_pixels={np.count_nonzero(difference)}, "
            f"max_difference={difference.max()}"
        )