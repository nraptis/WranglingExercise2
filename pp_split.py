# pp_split.py

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Union, Optional, List

from sklearn.model_selection import train_test_split

from category import Category
from image_utils import (
    load_image_rgb,
    save_image_png_local_sequenced,
)

PathLike = Union[str, Path]


def pp_split(
    categories: list[Category],
    directory_input: PathLike,
    directory_output_train: PathLike,
    directory_output_val: PathLike,
    directory_output_test: PathLike,
    split_ratio_train: float,
    split_ratio_val: float,
    split_ratio_test: float,
    random_seed: int | None,
    allowed_extensions: list[str],
) -> None:
    if not categories:
        raise ValueError("categories must be provided")

    if not allowed_extensions:
        raise ValueError("allowed_extensions must be provided")

    ratio_sum = split_ratio_train + split_ratio_val + split_ratio_test
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")

    if split_ratio_train <= 0.0:
        raise ValueError("split_ratio_train must be > 0")
    if split_ratio_val < 0.0:
        raise ValueError("split_ratio_val must be >= 0")
    if split_ratio_test < 0.0:
        raise ValueError("split_ratio_test must be >= 0")

    directory_input_root = Path(directory_input).resolve()

    directory_output_train_root = Path(directory_output_train).resolve()
    directory_output_val_root = Path(directory_output_val).resolve()
    directory_output_test_root = Path(directory_output_test).resolve()

    # Destructive reset, clear out those image files.
    if directory_output_train_root.exists():
        shutil.rmtree(directory_output_train_root)

    # Destructive reset, clear out those image files.
    if directory_output_val_root.exists():
        shutil.rmtree(directory_output_val_root)

    # Destructive reset, clear out those image files.
    if directory_output_test_root.exists():
        shutil.rmtree(directory_output_test_root)

    directory_output_train_root.mkdir(parents=True, exist_ok=True)
    directory_output_val_root.mkdir(parents=True, exist_ok=True)
    directory_output_test_root.mkdir(parents=True, exist_ok=True)

    allowed_extensions_normalized = {ext.lower() for ext in allowed_extensions}

    total_files_seen = 0
    total_files_written_train = 0
    total_files_written_val = 0
    total_files_written_test = 0
    total_files_failed = 0
    total_categories_skipped = 0

    for category in categories:
        category_input_directory = directory_input_root / category.folder

        if not category_input_directory.exists():
            print(f"[SKIP] missing category folder: {category_input_directory}")
            total_categories_skipped += 1
            continue

        category_file_paths: list[Path] = []

        for file_path in sorted(category_input_directory.iterdir()):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in allowed_extensions_normalized:
                continue

            category_file_paths.append(file_path)

        total_files_seen += len(category_file_paths)

        # Hard rule: must have at least 3 samples total
        if len(category_file_paths) < 3:
            print(f"[SKIP] {category.folder}: too few images (have={len(category_file_paths)}, need>=3)")
            total_categories_skipped += 1
            continue

        # Determine desired counts from ratios (rounded)
        desired_count_test = int(round(len(category_file_paths) * split_ratio_test))
        desired_count_val = int(round(len(category_file_paths) * split_ratio_val))

        # Ensure we don't request more than possible
        desired_count_test = min(desired_count_test, len(category_file_paths))
        remaining_after_test = len(category_file_paths) - desired_count_test

        desired_count_val = min(desired_count_val, remaining_after_test)
        desired_count_train = len(category_file_paths) - desired_count_test - desired_count_val

        # Ensure train is non-empty (must be, since train_ratio > 0)
        if desired_count_train <= 0:
            print(
                f"[SKIP] {category.folder}: split leaves no training samples "
                f"(train={desired_count_train}, val={desired_count_val}, test={desired_count_test})"
            )
            total_categories_skipped += 1
            continue

        # Split out test first
        if desired_count_test > 0:
            train_val_paths, test_paths = train_test_split(
                category_file_paths,
                test_size=desired_count_test,
                random_state=random_seed,
                shuffle=True,
            )
        else:
            train_val_paths = list(category_file_paths)
            test_paths = []

        # Split train vs val
        if desired_count_val > 0:
            train_paths, val_paths = train_test_split(
                train_val_paths,
                test_size=desired_count_val,
                random_state=random_seed,
                shuffle=True,
            )
        else:
            train_paths = list(train_val_paths)
            val_paths = []

        # Deterministic write order
        train_paths = sorted(train_paths, key=lambda p: p.as_posix().lower())
        val_paths = sorted(val_paths, key=lambda p: p.as_posix().lower())
        test_paths = sorted(test_paths, key=lambda p: p.as_posix().lower())

        category_output_train_directory = directory_output_train_root / category.folder
        category_output_val_directory = directory_output_val_root / category.folder
        category_output_test_directory = directory_output_test_root / category.folder

        train_sequence_number = 0
        val_sequence_number = 0
        test_sequence_number = 0

        for file_path in train_paths:
            try:
                image_rgb = load_image_rgb(file_path)
                save_image_png_local_sequenced(
                    image=image_rgb,
                    subdirectory=category_output_train_directory,
                    file_name=f"{category.folder}_train",
                    sequence_number=train_sequence_number,
                )
                train_sequence_number += 1
                total_files_written_train += 1
            except Exception as error:
                total_files_failed += 1
                print(f"[FAIL] {category.folder} train {file_path} : {error}")

        for file_path in val_paths:
            try:
                image_rgb = load_image_rgb(file_path)
                save_image_png_local_sequenced(
                    image=image_rgb,
                    subdirectory=category_output_val_directory,
                    file_name=f"{category.folder}_val",
                    sequence_number=val_sequence_number,
                )
                val_sequence_number += 1
                total_files_written_val += 1
            except Exception as error:
                total_files_failed += 1
                print(f"[FAIL] {category.folder} val {file_path} : {error}")

        for file_path in test_paths:
            try:
                image_rgb = load_image_rgb(file_path)
                save_image_png_local_sequenced(
                    image=image_rgb,
                    subdirectory=category_output_test_directory,
                    file_name=f"{category.folder}_test",
                    sequence_number=test_sequence_number,
                )
                test_sequence_number += 1
                total_files_written_test += 1
            except Exception as error:
                total_files_failed += 1
                print(f"[FAIL] {category.folder} test {file_path} : {error}")

        print(
            f"[OK] {category.folder}: "
            f"train={len(train_paths)} val={len(val_paths)} test={len(test_paths)}"
        )

    print(
        f"[DONE] pp_split | "
        f"seen={total_files_seen} "
        f"train_written={total_files_written_train} "
        f"val_written={total_files_written_val} "
        f"test_written={total_files_written_test} "
        f"failed={total_files_failed} "
        f"skipped_categories={total_categories_skipped}"
    )
