
from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "images" / "output"
ORIGINAL = ROOT / "images" / "original"
NOISY = ROOT / "images" / "noisy"

size = "1024"
files = [
    ("Clean original", ORIGINAL / f"clean_{size}x{size}.pgm"),
    ("Noisy input", NOISY / f"noisy_{size}x{size}.pgm"),
    ("CPU output", OUT / f"cpu_{size}.pgm"),
    ("Basic CUDA", OUT / f"basic_double_{size}.pgm"),
    ("Shared CUDA", OUT / f"shared_double_{size}.pgm"),
]

missing = [str(path) for _, path in files if not path.exists()]
if missing:
    print("Missing files:")
    for path in missing:
        print(path)
    raise SystemExit("Check the filenames before continuing.")

thumb_size = 320
label_height = 42
gap = 16
margin = 16

canvas_width = margin * 2 + len(files) * thumb_size + (len(files) - 1) * gap
canvas_height = margin * 2 + thumb_size + label_height

canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
draw = ImageDraw.Draw(canvas)

for i, (label, path) in enumerate(files):
    with Image.open(path) as image:
        image = image.convert("L")
        image.thumbnail((thumb_size, thumb_size))

    x = margin + i * (thumb_size + gap)
    y = margin + label_height

    # Enlarge each image to the same display size.
    image = image.resize((thumb_size, thumb_size))
    canvas.paste(image.convert("RGB"), (x, y))
    draw.text((x, margin), label, fill="black")

output_path = OUT / "demo_comparison_1024.png"
canvas.save(output_path)
print(f"Saved comparison image: {output_path}")
