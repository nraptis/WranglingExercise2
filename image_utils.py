# image_utils.py

from __future__ import annotations

from pathlib import Path
from typing import Union

from PIL import Image

PathLike = Union[str, Path]


def load_image_rgb(file_path: PathLike) -> Image.Image:
    """
    Load an image from disk and guarantee RGB mode.

    - Accepts str or Path
    - Raises if file cannot be opened
    - Caller owns the returned Image object
    """
    p = Path(file_path)

    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    with Image.open(p) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image.copy()

def save_image_png_local(
    image: Image.Image,
    subdirectory: PathLike,
    file_name: str,
) -> Path:
    """
    Save an Image as PNG to a local subdirectory.

    Rules (strict by design):
      - file_name MUST NOT contain an extension
      - '.png' is always appended
      - All parent directories are created
      - Works from notebooks or project root
      - Returns the full output Path

    Example:
      save_image_png_local(img, "Step B - Center Cropped/eosinophil", "eosinophil_000123")
    """
    if "." in file_name:
        raise ValueError(
            f"file_name must NOT include an extension: '{file_name}'"
        )

    out_dir = Path(subdirectory)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{file_name}.png"

    # Always save as RGB PNG
    if image.mode != "RGB":
        image = image.convert("RGB")

    image.save(out_path, format="PNG")

    return out_path
