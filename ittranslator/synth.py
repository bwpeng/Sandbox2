"""Generate real-life-style training pictures of text.

Collecting and hand-labelling thousands of street/sign/product photos is the
classic bottleneck for training a text recogniser, so the field standard is to
*synthesise* labelled data that imitates real-world conditions: photographic
backgrounds, uneven lighting, blur, noise and rotation. The images produced
here are deliberately noisy so the model learns robust patterns rather than
clean fonts.

The same routine is used both to seed ``training_data/`` and (optionally) to
augment it on the fly during training.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# A small bank of realistic words/phrases you'd find on signs, products and
# notices. Kept short so they fit the recogniser's fixed input width.
WORD_BANK = [
    "STOP", "EXIT", "OPEN", "CLOSED", "PUSH", "PULL", "SALE", "WELCOME",
    "Coffee", "Bakery", "Pharmacy", "Station", "Airport", "Parking",
    "Danger", "Caution", "No Entry", "One Way", "For Sale", "Hello",
    "Thank you", "Good morning", "Fresh Fruit", "Market", "Hospital",
    "Library", "School", "Police", "Hotel", "Restaurant", "Museum",
    "Departure", "Arrival", "Platform 9", "Gate 21", "Room 104",
    "Discount 50%", "Free Wifi", "Cash Only", "Keep Left", "Slow Down",
]


def _load_font(size: int) -> ImageFont.ImageFont:
    """Pick a TrueType font if the system has one, else Pillow's bitmap font."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _photographic_background(width: int, height: int, rng: random.Random) -> Image.Image:
    """A messy, photo-like background: blurred gradient + colour blobs + noise."""
    base = Image.new("RGB", (width, height))
    px = np.zeros((height, width, 3), dtype=np.float32)

    # Diagonal colour gradient.
    c0 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    c1 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    for x in range(width):
        t = x / max(1, width - 1)
        px[:, x, :] = (1 - t) * c0 + t * c1

    # A few soft colour blobs to break up the gradient.
    for _ in range(rng.randint(2, 5)):
        cx, cy = rng.randint(0, width), rng.randint(0, height)
        radius = rng.randint(height // 2, width)
        colour = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        yy, xx = np.mgrid[0:height, 0:width]
        mask = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2))
        px += mask[..., None] * (colour - px) * rng.uniform(0.2, 0.6)

    px = np.clip(px, 0, 255).astype(np.uint8)
    base = Image.fromarray(px, "RGB").filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    return base


def _text_colour(rng: random.Random, bg: Image.Image) -> tuple[int, int, int]:
    """Choose a text colour with enough contrast against the background mean."""
    mean = np.array(bg).reshape(-1, 3).mean(axis=0)
    if mean.mean() > 127:                 # bright background -> dark text
        return tuple(rng.randint(0, 70) for _ in range(3))
    return tuple(rng.randint(185, 255) for _ in range(3))


def render_sample(
    text: str,
    width: int,
    height: int,
    rng: random.Random | None = None,
) -> Image.Image:
    """Render ``text`` onto a noisy, real-life-looking background.

    Returns a grayscale ``PIL.Image`` of size ``(width, height)``.
    """
    rng = rng or random.Random()
    # Render on a larger canvas so rotation/perspective don't clip, then resize.
    canvas_w, canvas_h = width * 2, height * 2
    img = _photographic_background(canvas_w, canvas_h, rng)
    draw = ImageDraw.Draw(img)

    font_size = int(canvas_h * rng.uniform(0.45, 0.7))
    font = _load_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (canvas_w - tw) // 2 - bbox[0] + rng.randint(-canvas_w // 12, canvas_w // 12)
    ty = (canvas_h - th) // 2 - bbox[1] + rng.randint(-canvas_h // 12, canvas_h // 12)

    colour = _text_colour(rng, img)
    # Subtle shadow/outline for legibility, like embossed signage.
    if rng.random() < 0.6:
        shadow = tuple(max(0, c - 120) for c in colour)
        draw.text((tx + 1, ty + 1), text, font=font, fill=shadow)
    draw.text((tx, ty), text, font=font, fill=colour)

    # Geometric jitter: small rotation.
    img = img.rotate(rng.uniform(-6, 6), resample=Image.BILINEAR, expand=False)

    # Photometric noise + blur to mimic camera capture.
    if rng.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.2)))
    arr = np.array(img).astype(np.float32)
    arr += rng.uniform(0, 18) * np.random.randn(*arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")

    return img.convert("L").resize((width, height), Image.BILINEAR)


def generate_dataset(
    out_dir: Path,
    labels_csv: Path,
    count: int,
    width: int,
    height: int,
    seed: int = 0,
) -> int:
    """Create ``count`` labelled images under ``out_dir`` and write a CSV.

    The CSV has two columns, ``filename,text``. Returns the number written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        text = rng.choice(WORD_BANK)
        img = render_sample(text, width, height, rng)
        filename = f"sample_{i:04d}.png"
        img.save(out_dir / filename)
        # Escape quotes/commas so the CSV stays well-formed.
        safe = text.replace('"', '""')
        rows.append(f'{filename},"{safe}"')

    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    labels_csv.write_text("filename,text\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)
