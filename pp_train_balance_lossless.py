# pp_train_balance_lossless.py

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Union

from category import Category
from image_utils import (
    load_image_rgb,
    save_image_png_local,
    apply_lossless_transform,
    get_unique_lossless_transforms,
    ImageTransformLossless,
)

PathLike = Union[str, Path]

def pp_train_balance_lossless(
    categories: list[Category],
    directory_input_train: PathLike,
    directory_output_train_balanced: PathLike,
    target_count_per_category: int,
    random_seed: int | None,
    allowed_extensions: list[str],
) -> None:
    if not categories:
        raise ValueError("categories must be provided")

    if target_count_per_category <= 0:
        raise ValueError("target_count_per_category must be > 0")

    if not allowed_extensions:
        raise ValueError("allowed_extensions must be provided")

    directory_input_train_root = Path(directory_input_train).resolve()
    directory_output_train_balanced_root = Path(directory_output_train_balanced).resolve()

    # Destructive reset, clear out those image files.
    if directory_output_train_balanced_root.exists():
        shutil.rmtree(directory_output_train_balanced_root)
    
    directory_output_train_balanced_root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(random_seed)

    allowed_extensions_set = set(allowed_extensions)

    total_categories_skipped = 0
    total_files_seen = 0

    total_files_written = 0
    total_files_failed = 0

    for category in categories:
        category_input_directory = directory_input_train_root / category.folder
        category_output_directory = directory_output_train_balanced_root / category.folder

        if not category_input_directory.exists():
            print(f"[SKIP] missing category folder: {category_input_directory}")
            total_categories_skipped += 1
            continue

        candidate_file_paths: list[Path] = []
        for file_path in sorted(category_input_directory.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix not in allowed_extensions_set:
                continue
            candidate_file_paths.append(file_path)

        total_files_seen += len(candidate_file_paths)

        if len(candidate_file_paths) == 0:
            print(f"[SKIP] {category.folder}: no valid files found")
            total_categories_skipped += 1
            continue

        category_output_directory.mkdir(parents=True, exist_ok=True)

        if len(candidate_file_paths) > target_count_per_category:
            written, failed = pp_train_balance_lossless_surplus(
                category=category,
                candidate_file_paths=candidate_file_paths,
                category_output_directory=category_output_directory,
                target_count_per_category=target_count_per_category,
                rng=rng,
            )
        else:
            written, failed = pp_train_balance_lossless_deficit(
                category=category,
                candidate_file_paths=candidate_file_paths,
                category_output_directory=category_output_directory,
                target_count_per_category=target_count_per_category,
                rng=rng,
            )

        total_files_written += written
        total_files_failed += failed

    print(
        f"[DONE] pp_train_balance_lossless | "
        f"seen={total_files_seen} "
        f"written={total_files_written} "
        f"failed={total_files_failed} "
        f"skipped_categories={total_categories_skipped}"
    )


def pp_train_balance_lossless_surplus(
    category: Category,
    candidate_file_paths: list[Path],
    category_output_directory: Path,
    target_count_per_category: int,
    rng: random.Random,
) -> tuple[int, int]:
    
    files_written = 0
    files_failed = 0

    remaining_candidates = list(candidate_file_paths)

    output_index = 0

    while files_written < target_count_per_category and remaining_candidates:
        chosen_index = rng.randrange(len(remaining_candidates))
        file_path = remaining_candidates.pop(chosen_index)

        try:
            image_rgb = load_image_rgb(file_path)

            file_name = f"{category.folder}_bal_{output_index:04d}_orig"
            save_image_png_local(
                image=image_rgb,
                subdirectory=category_output_directory,
                file_name=file_name,
            )

            output_index += 1
            files_written += 1

        except Exception as error:
            files_failed += 1
            print(f"[FAIL] {category.folder} surplus {file_path} : {error}")

    if files_written < target_count_per_category:
        print(
            f"[WARN] {category.folder}: surplus selection underfilled "
            f"(written={files_written}, target={target_count_per_category}, failed={files_failed})"
        )
    else:
        print(
            f"[OK] {category.folder}: surplus selected={files_written} "
            f"(target={target_count_per_category}, failed={files_failed})"
        )

    return files_written, files_failed


def pp_train_balance_lossless_deficit(
    category: Category,
    candidate_file_paths: list[Path],
    category_output_directory: Path,
    target_count_per_category: int,
    rng: random.Random,
) -> tuple[int, int]:
    
    files_written = 0
    files_failed = 0

    # Exclude identity transform since we are already copying originals.
    all_transforms = get_unique_lossless_transforms()
    augmentation_transforms: list[ImageTransformLossless] = [
        t for t in all_transforms
        if not (t.flip_h is False and t.flip_v is False and (t.rotation % 360) == 0)
    ]

    if len(augmentation_transforms) == 0:
        print(f"[WARN] {category.folder}: no augmentation transforms available")
        return 0, 0

    # 1) Copy originals (validate by actually loading)
    valid_source_paths: list[Path] = []

    output_index = 0

    for file_path in sorted(candidate_file_paths, key=lambda p: p.as_posix().lower()):
        if files_written >= target_count_per_category:
            break

        try:
            image_rgb = load_image_rgb(file_path)

            file_name = f"{category.folder}_bal_{output_index:04d}_orig"
            save_image_png_local(
                image=image_rgb,
                subdirectory=category_output_directory,
                file_name=file_name,
            )

            valid_source_paths.append(file_path)

            output_index += 1
            files_written += 1

        except Exception as error:
            files_failed += 1
            print(f"[FAIL] {category.folder} deficit-orig {file_path} : {error}")

    if len(valid_source_paths) == 0:
        print(f"[SKIP] {category.folder}: no valid originals could be loaded")
        return files_written, files_failed

    if files_written >= target_count_per_category:
        print(
            f"[OK] {category.folder}: deficit resolved by originals alone "
            f"(written={files_written}, target={target_count_per_category}, failed={files_failed})"
        )
        return files_written, files_failed

    # 2) Build per-source shuffled transform lists + pointers
    #    We keep this low-tech: list + index pointer. Low count, not bottleneck.
    per_source_transform_lists: list[list[ImageTransformLossless]] = []
    per_source_transform_index: list[int] = []

    for _ in valid_source_paths:
        transforms_for_source = list(augmentation_transforms)
        rng.shuffle(transforms_for_source)
        per_source_transform_lists.append(transforms_for_source)
        per_source_transform_index.append(0)

    # 3) Round-robin augmentation passes
    keep_going = True

    while files_written < target_count_per_category and keep_going:
        keep_going = False

        for source_index, source_path in enumerate(valid_source_paths):
            if files_written >= target_count_per_category:
                break

            transform_list = per_source_transform_lists[source_index]
            transform_cursor = per_source_transform_index[source_index]

            if transform_cursor >= len(transform_list):
                continue  # this source is exhausted

            transform = transform_list[transform_cursor]
            per_source_transform_index[source_index] = transform_cursor + 1

            try:
                image_rgb = load_image_rgb(source_path)
                transformed = apply_lossless_transform(image_rgb, transform)

                h = 1 if transform.flip_h else 0
                v = 1 if transform.flip_v else 0
                r = transform.rotation % 360

                file_name = (
                    f"{category.folder}_bal_{output_index:04d}"
                    f"_src{source_index:04d}"
                    f"_r{r:03d}_h{h}v{v}"
                )

                save_image_png_local(
                    image=transformed,
                    subdirectory=category_output_directory,
                    file_name=file_name,
                )

                output_index += 1
                files_written += 1
                keep_going = True

            except Exception as error:
                files_failed += 1
                print(f"[FAIL] {category.folder} deficit-aug {source_path} : {error}")

    if files_written < target_count_per_category:
        max_possible = len(valid_source_paths) + (len(valid_source_paths) * len(augmentation_transforms))
        print(
            f"[WARN] {category.folder}: deficit underfilled "
            f"(written={files_written}, target={target_count_per_category}, "
            f"valid_sources={len(valid_source_paths)}, aug_per_source={len(augmentation_transforms)}, "
            f"max_possible={max_possible}, failed={files_failed})"
        )
    else:
        print(
            f"[OK] {category.folder}: deficit padded to target "
            f"(written={files_written}, target={target_count_per_category}, failed={files_failed})"
        )

    return files_written, files_failed
