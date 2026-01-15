# pp_category_merge_and_rename.py

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Union

from category import CategoryMapping
from image_utils import (
    load_image_rgb,
    save_image_png_local_sequenced,
)

PathLike = Union[str, Path]


def pp_category_merge_and_rename(
    category_mappings: list[CategoryMapping],
    directory_input: PathLike,
    directory_output: PathLike,
    allowed_extensions: list[str],
) -> None:
    if not category_mappings:
        raise ValueError("category_mappings must be provided")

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
    total_source_categories_missing = 0
    total_mappings_processed = 0

    for category_mapping in category_mappings:
        mapping_output_directory = directory_output_root / category_mapping.name
        mapping_output_directory.mkdir(parents=True, exist_ok=True)

        sequence_number = 0
        mapping_files_seen = 0
        mapping_source_categories_missing = 0

        # We build a deterministic ordered list of input file paths
        input_file_paths: list[Path] = []

        for original_category in category_mapping.original_categories:
            original_category_input_directory = directory_input_root / original_category.folder

            if not original_category_input_directory.exists():
                print(
                    f"[WARN] mapping='{category_mapping.name}' "
                    f"missing source category folder: {original_category_input_directory}"
                )
                total_source_categories_missing += 1
                mapping_source_categories_missing += 1
                continue

            for file_path in original_category_input_directory.iterdir():
                if not file_path.is_file():
                    continue

                if file_path.suffix.lower() not in allowed_extensions_normalized:
                    continue

                input_file_paths.append(file_path)

        input_file_paths = sorted(input_file_paths, key=lambda p: p.as_posix().lower())

        for file_path in input_file_paths:
            total_files_seen += 1
            mapping_files_seen += 1

            try:
                image_rgb = load_image_rgb(file_path)

                save_image_png_local_sequenced(
                    image=image_rgb,
                    subdirectory=mapping_output_directory,
                    file_name=category_mapping.name,
                    sequence_number=sequence_number
                )

                sequence_number += 1
                total_files_written += 1

            except Exception as error:
                total_files_failed += 1
                print(f"[FAIL] mapping='{category_mapping.name}' {file_path} : {error}")

        total_mappings_processed += 1

        if sequence_number == 0:
            print(
                f"[WARN] mapping='{category_mapping.name}': "
                f"no valid images processed "
                f"(seen={mapping_files_seen}, missing_source_categories={mapping_source_categories_missing})"
            )
        else:
            print(
                f"[OK] mapping='{category_mapping.name}': "
                f"processed={sequence_number} "
                f"(seen={mapping_files_seen}, missing_source_categories={mapping_source_categories_missing})"
            )

    print(
        f"[DONE] pp_category_merge_and_rename | "
        f"seen={total_files_seen} "
        f"written={total_files_written} "
        f"failed={total_files_failed} "
        f"missing_source_categories={total_source_categories_missing} "
        f"mappings_processed={total_mappings_processed}"
    )
