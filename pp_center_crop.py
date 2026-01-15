from __future__ import annotations
import shutil
from pathlib import Path
from typing import Union, List
from PIL import Image
from category import Category
from image_utils import (
    load_image_rgb,
    save_image_png_local_sequenced,
    center_crop_square,
)

PathLike = Union[str, Path]

def pp_center_crop(
    categories: list[Category],
    size: int,
    directory_input: PathLike,
    directory_output: PathLike,
    allowed_extensions: list[str],
) -> None:
    if size <= 0:
        raise ValueError("size must be > 0")

    if not allowed_extensions:
        raise ValueError("allowed_extensions must be provided")

    directory_input_root = Path(directory_input).resolve()
    directory_output_root = Path(directory_output).resolve()

    # Destructive reset, clear out those image files.
    if directory_output_root.exists():
        shutil.rmtree(directory_output_root)

    directory_output_root.mkdir(parents=True, exist_ok=True)

    allowed_extensions_normalized = {ext.lower() for ext in allowed_extensions}

    total_files_seen = 0
    total_files_written = 0
    total_files_failed = 0
    total_categories_skipped = 0

    for category in categories:
        category_input_directory = directory_input_root / category.folder
        category_output_directory = directory_output_root / category.folder

        if not category_input_directory.exists():
            print(f"[SKIP] missing category folder: {category_input_directory}")
            total_categories_skipped += 1
            continue

        sequence_number = 0

        for file_path in sorted(category_input_directory.iterdir()):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in allowed_extensions_normalized:
                continue

            total_files_seen += 1

            try:
                image_rgb = load_image_rgb(file_path)
                cropped_image = center_crop_square(image_rgb, size=size)

                save_image_png_local_sequenced(
                    image=cropped_image,
                    subdirectory=category_output_directory,
                    file_name=category.folder,
                    sequence_number=sequence_number
                )

                sequence_number += 1
                total_files_written += 1

            except Exception as error:
                total_files_failed += 1
                print(f"[FAIL] {file_path} : {error}")

        if sequence_number == 0:
            print(f"[WARN] {category.folder}: no valid images processed")
        else:
            print(f"[OK] {category.folder}: processed={sequence_number}")

    print(
        f"[DONE] pp_center_crop | "
        f"seen={total_files_seen} "
        f"written={total_files_written} "
        f"failed={total_files_failed} "
        f"skipped_categories={total_categories_skipped}"
    )
