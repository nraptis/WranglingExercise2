# image_utils.py

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Union
from PIL import Image

PathLike = Union[str, Path]

@dataclass(frozen=True)
class ImageTransformLossless:
    flip_h: bool
    flip_v: bool
    rotation: int  # must be one of {0, 90, 180, 270}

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

def save_image_png_local_sequenced(
    image: Image.Image,
    subdirectory: PathLike,
    file_name: str,
    sequence_number: int,
    leading_zeros: int = 5
) -> Path:
    """
    Save as: <file_name>_<zero-padded sequence>.png, using save_image_png_local().

    Rules:
      - file_name MUST NOT contain an extension
      - sequence_number must be >= 0
      - leading_zeros must be >= 1
      - Adds ".png" via save_image_png_local
    """
    if sequence_number < 0:
        raise ValueError("sequence_number must be >= 0")
    if leading_zeros <= 0:
        raise ValueError("leading_zeros must be >= 1")
    seqence_string = f"{sequence_number:0{leading_zeros}d}"
    composed_name = f"{file_name}_{seqence_string}"
    return save_image_png_local(
        image=image,
        subdirectory=subdirectory,
        file_name=composed_name,
    )

def center_crop_square(image: Image.Image, size: int) -> Image.Image:
    """
    Resize so the shortest side == size, then center-crop a size x size square.
    """
    orig_w, orig_h = image.size

    if orig_w <= orig_h:
        # width is the limiting dimension
        new_w = size
        new_h = int(round(orig_h * (size / orig_w)))
    else:
        # height is the limiting dimension
        new_h = size
        new_w = int(round(orig_w * (size / orig_h)))

    resized = image.resize((new_w, new_h), Image.BICUBIC)

    left = (new_w - size) // 2
    top = (new_h - size) // 2
    right = left + size
    bottom = top + size

    return resized.crop((left, top, right, bottom))

def apply_lossless_transform_base(
    img: Image.Image,
    flip_h: bool,
    flip_v: bool,
    rotation: int,
) -> Image.Image:
    """
    Apply flips and rotation using only lossless pixel-perfect operations.
    rotation must be one of {0, 90, 180, 270}.
    """
    out = img

    # Flips (pixel-perfect)
    if flip_h:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if flip_v:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    # Rotations (pixel-perfect)
    rotation = rotation % 360
    if rotation == 90:
        out = out.transpose(Image.Transpose.ROTATE_90)
    elif rotation == 180:
        out = out.transpose(Image.Transpose.ROTATE_180)
    elif rotation == 270:
        out = out.transpose(Image.Transpose.ROTATE_270)
    elif rotation == 0:
        pass
    else:
        raise ValueError("rotation must be one of {0, 90, 180, 270}")

    return out


def apply_lossless_transform(
    img: Image.Image,
    transform: "ImageTransformLossless",
) -> Image.Image:
    """
    Convenience wrapper that takes an ImageTransformLossless and delegates to
    apply_lossless_transform_base.
    """
    return apply_lossless_transform_base(
        img=img,
        flip_h=transform.flip_h,
        flip_v=transform.flip_v,
        rotation=transform.rotation,
    )

def get_unique_lossless_transforms() -> list[ImageTransformLossless]:
    """
    Canonical set of lossless image transforms.
    Verified empirically to produce unique pixel results.
    """
    transforms: list[ImageTransformLossless] = []

    for rotation in (0, 90, 180, 270):
        # no flips
        transforms.append(
            ImageTransformLossless(
                flip_h=False,
                flip_v=False,
                rotation=rotation,
            )
        )

        # vertical flip only
        transforms.append(
            ImageTransformLossless(
                flip_h=False,
                flip_v=True,
                rotation=rotation,
            )
        )

    return transforms