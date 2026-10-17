
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image


# Project directories
ROOT = Path(__file__).resolve().parent
ORIGINAL_DIR = ROOT / "images" / "original"
NOISY_DIR = ROOT / "images" / "noisy"
OUTPUT_DIR = ROOT / "images" / "output"
RESULTS_DIR = ROOT / "results"

IMAGE_SIZES = ["256", "512", "1024"]


def read_pgm(path):
    """Read a grayscale image and return a float64 NumPy array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64)


def calculate_psnr(reference, test):
    """Calculate PSNR in dB for 8-bit grayscale images."""
    mse = np.mean((reference - test) ** 2)

    if mse == 0:
        return float("inf")

    return 10.0 * math.log10((255.0 ** 2) / mse)


def calculate_ssim(reference, test, window_size=7):
    """
    Calculate grayscale SSIM using a 7x7 uniform window
    and the standard 8-bit constants C1 and C2.
    """
    if reference.shape != test.shape:
        raise ValueError("Reference and test images have different dimensions.")

    # SSIM requires a local window. Use a smaller odd window
    # only if an image is smaller than the default window.
    size = min(window_size, reference.shape[0], reference.shape[1])
    if size % 2 == 0:
        size -= 1

    if size < 1:
        raise ValueError("Image dimensions are too small for SSIM.")

    pad = size // 2

    # Reflect padding avoids introducing an artificial black border.
    ref = np.pad(reference, pad, mode="reflect")
    tst = np.pad(test, pad, mode="reflect")

    # Local means using a uniform window.
    def local_mean(image):
        result = np.zeros(reference.shape, dtype=np.float64)
        for dy in range(size):
            for dx in range(size):
                result += image[dy:dy + reference.shape[0],
                                dx:dx + reference.shape[1]]
        return result / (size * size)

    mu_ref = local_mean(ref)
    mu_tst = local_mean(tst)

    ref_sq = local_mean(ref * ref)
    tst_sq = local_mean(tst * tst)
    cross = local_mean(ref * tst)

    var_ref = np.maximum(ref_sq - mu_ref * mu_ref, 0.0)
    var_tst = np.maximum(tst_sq - mu_tst * mu_tst, 0.0)
    covar = cross - mu_ref * mu_tst

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    numerator = (
        (2 * mu_ref * mu_tst + c1)
        * (2 * covar + c2)
    )
    denominator = (
        (mu_ref * mu_ref + mu_tst * mu_tst + c1)
        * (var_ref + var_tst + c2)
    )

    return float(np.mean(numerator / denominator))

def validate_metrics():
    print("Validating PSNR and SSIM calculations...\n")

    # Test 1: Identical images
    image = np.full((32, 32), 100, dtype=np.float64)

    psnr = calculate_psnr(image, image)
    ssim = calculate_ssim(image, image)

    print("Test 1: Identical images")
    print("PSNR is infinite:", math.isinf(psnr))
    print("SSIM:", ssim)

    assert math.isinf(psnr), "Identical images should have infinite PSNR."
    assert abs(ssim - 1.0) < 1e-10, "Identical images should have SSIM = 1."

    # Test 2: Known pixel difference
    reference = np.zeros((32, 32), dtype=np.float64)
    test = np.zeros((32, 32), dtype=np.float64)
    test[0, 0] = 10

    psnr = calculate_psnr(reference, test)
    expected_psnr = 10.0 * math.log10(
        (255.0 ** 2) / ((10.0 ** 2) / (32 * 32))
    )

    print("\nTest 2: One pixel differs by 10")
    print(f"Calculated PSNR: {psnr:.6f} dB")
    print(f"Expected PSNR:   {expected_psnr:.6f} dB")

    assert abs(psnr - expected_psnr) < 1e-10, "PSNR test failed."

    # Test 3: Different image compared with itself
    rng = np.random.default_rng(42)
    random_image = rng.integers(
        0, 256, size=(32, 32)
    ).astype(np.float64)

    psnr = calculate_psnr(random_image, random_image)
    ssim = calculate_ssim(random_image, random_image)

    print("\nTest 3: Random image compared with itself")
    print("PSNR is infinite:", math.isinf(psnr))
    print("SSIM:", ssim)

    assert math.isinf(psnr)
    assert abs(ssim - 1.0) < 1e-10

    print("\nAll metric validation tests passed.")



def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for size in IMAGE_SIZES:
        clean_path = ORIGINAL_DIR / f"clean_{size}x{size}.pgm"
        noisy_path = NOISY_DIR / f"noisy_{size}x{size}.pgm"

        # Use the exact output filenames created by your programs.
        output_files = {
            "Noisy input": noisy_path,
            "CPU": OUTPUT_DIR / f"cpu_{size}.pgm",
            "Basic CUDA double": OUTPUT_DIR / f"basic_double_{size}.pgm",
            "Shared CUDA double": OUTPUT_DIR / f"shared_double_{size}.pgm",
        }

        if not clean_path.exists():
            print(f"SKIPPED {size}: clean image not found: {clean_path}")
            continue

        clean = read_pgm(clean_path)

        for method, path in output_files.items():
            if not path.exists():
                print(f"SKIPPED {size} / {method}: file not found: {path}")
                continue

            test = read_pgm(path)

            if test.shape != clean.shape:
                print(f"SKIPPED {size} / {method}: image dimensions differ")
                continue

            psnr = calculate_psnr(clean, test)
            ssim = calculate_ssim(clean, test)

            rows.append({
                "Image size": size,
                "Method": method,
                "PSNR (dB)": psnr,
                "SSIM": ssim,
            })

            psnr_text = "inf" if math.isinf(psnr) else f"{psnr:.4f}"
            print(
                f"{size} | {method:20s} | "
                f"PSNR = {psnr_text:>8s} dB | SSIM = {ssim:.6f}"
            )

    csv_path = RESULTS_DIR / "quality_metrics.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["Image size", "Method", "PSNR (dB)", "SSIM"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to: {csv_path}")
    print(f"Number of evaluated images: {len(rows)}")

if __name__ == "__main__":
    validate_metrics()
    main()
