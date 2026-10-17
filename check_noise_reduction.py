
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "images" / "original"
NOISY = ROOT / "images" / "noisy"
OUTPUT = ROOT / "images" / "output"

size = "1024"

files = {
    "Noisy input": NOISY / f"noisy_{size}x{size}.pgm",
    "CPU output": OUTPUT / f"cpu_{size}.pgm",
    "Basic CUDA": OUTPUT / f"basic_double_{size}.pgm",
    "Shared CUDA": OUTPUT / f"shared_double_{size}.pgm",
}

def read_image(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float64)

clean = read_image(ORIGINAL / f"clean_{size}x{size}.pgm")

# Background region: outside the central rectangle and away from edges.
region = (slice(400, 600), slice(100, 200))
clean_region = clean[region]

print("Background-region error relative to clean reference\n")

for name, path in files.items():
    if not path.exists():
        print(f"Missing file: {path}")
        continue

    image = read_image(path)
    difference = image[region] - clean_region

    rmse = np.sqrt(np.mean(difference ** 2))
    mean_absolute_error = np.mean(np.abs(difference))

    print(
        f"{name:18s} | "
        f"RMSE = {rmse:8.4f} | "
        f"MAE = {mean_absolute_error:8.4f}"
    )
