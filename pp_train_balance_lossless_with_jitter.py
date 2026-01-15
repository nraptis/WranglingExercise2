# pp_train_balance_lossless_with_jitter.py

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from category import Category
from image_utils import (
    load_image_rgb,
    save_image_png_local,
    ImageTransformWithJitter,
    apply_transform_with_jitter,
    get_unique_lossless_transforms,
)

PathLike = Union[str, Path]


@dataclass
class _PerSamplePlan:
    """
    Each sample owns:
      - a shuffled list of combined (lossless + jitter) transforms, EXCLUDING identity
      - with the identity transform inserted at the front
      - and a cursor (index) indicating where we are in that list
    """
    source_path: Path
    transforms: list[ImageTransformWithJitter]
    index: int = 0


def _is_identity(t: ImageTransformWithJitter) -> bool:
    return (
        (t.flip_h is False)
        and (t.flip_v is False)
        and ((t.rotation % 360) == 0)
        and (t.dx == 0)
        and (t.dy == 0)
    )


def pp_train_balance_lossless_with_jitter(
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

    # Destructive reset
    if directory_output_train_balanced_root.exists():
        shutil.rmtree(directory_output_train_balanced_root)
    directory_output_train_balanced_root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(random_seed)
    allowed_extensions_set = set(allowed_extensions)

    total_categories_skipped = 0
    total_files_seen = 0
    total_files_written = 0
    total_files_failed = 0

    # Lossless transforms (includes identity in the canonical list)
    lossless_transforms = get_unique_lossless_transforms()

    # Jitter offsets (you can expand this later if you want)
    jitter_offsets: list[tuple[int, int]] = [
        (0, 0),
        (-5, 0),
        (5, 0),
        (0, -5),
        (0, 5),
    ]

    # 1) Build the FULL combined transform set (lossless x jitter)
    #    We'll later remove identity for the "shuffled augmentations" list.
    combined_transforms: list[ImageTransformWithJitter] = []
    for lt in lossless_transforms:
        r = lt.rotation % 360
        if r not in (0, 90, 180, 270):
            raise ValueError("lossless rotation must be one of {0, 90, 180, 270}")

        for (dx, dy) in jitter_offsets:
            combined_transforms.append(
                ImageTransformWithJitter(
                    flip_h=lt.flip_h,
                    flip_v=lt.flip_v,
                    rotation=r,
                    dx=dx,
                    dy=dy,
                )
            )

    # Identity transform (the one we prepend)
    identity = ImageTransformWithJitter(
        flip_h=False,
        flip_v=False,
        rotation=0,
        dx=0,
        dy=0,
    )

    # Everything except identity (this is what gets shuffled per-sample)
    augmentation_transforms: list[ImageTransformWithJitter] = [
        t for t in combined_transforms if not _is_identity(t)
    ]
    if not augmentation_transforms:
        raise ValueError("No augmentation transforms available (unexpected)")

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

        if not candidate_file_paths:
            print(f"[SKIP] {category.folder}: no valid files found")
            total_categories_skipped += 1
            continue

        category_output_directory.mkdir(parents=True, exist_ok=True)

        files_written = 0
        files_failed = 0
        output_index = 0

        # Validate sources by loading once
        valid_source_paths: list[Path] = []
        for file_path in sorted(candidate_file_paths, key=lambda p: p.as_posix().lower()):
            try:
                _ = load_image_rgb(file_path)
                valid_source_paths.append(file_path)
            except Exception as error:
                files_failed += 1
                print(f"[FAIL] {category.folder} load {file_path} : {error}")

        if not valid_source_paths:
            print(f"[SKIP] {category.folder}: no valid images could be loaded")
            total_categories_skipped += 1
            total_files_written += files_written
            total_files_failed += files_failed
            continue

        # 2) Create per-sample plan:
        #    - shuffled list of combined augmentations excluding identity
        #    - prepend identity at the front
        #    - cursor starts at 0
        plans: list[_PerSamplePlan] = []
        for src in valid_source_paths:
            lst = list(augmentation_transforms)
            rng.shuffle(lst)
            lst.insert(0, identity)
            plans.append(_PerSamplePlan(source_path=src, transforms=lst, index=0))

        # 3) Linear round-robin pass through all samples:
        #    Each pass gives each sample at most ONE image (advances cursor by 1).
        #    This keeps counts roughly even per sample.
        keep_going = True
        while files_written < target_count_per_category and keep_going:
            keep_going = False

            for plan_index, plan in enumerate(plans):
                if files_written >= target_count_per_category:
                    break

                if plan.index >= len(plan.transforms):
                    continue  # this sample exhausted

                t = plan.transforms[plan.index]
                plan.index += 1

                try:
                    base_img = load_image_rgb(plan.source_path)
                    out_img = apply_transform_with_jitter(base_img, t, fill_rgb=(255, 255, 255))

                    h = 1 if t.flip_h else 0
                    v = 1 if t.flip_v else 0
                    r = t.rotation % 360

                    # Name includes which *source sample* and which transform index we used.
                    # (plan.index was already advanced, so "used_idx" is plan.index-1)
                    used_idx = plan.index - 1

                    file_name = (
                        f"{category.folder}_bal_{output_index:04d}"
                        f"_src{plan_index:04d}"
                        f"_ti{used_idx:04d}"
                        f"_r{r:03d}_h{h}v{v}"
                        f"_dx{t.dx:+03d}_dy{t.dy:+03d}"
                    )

                    save_image_png_local(
                        image=out_img,
                        subdirectory=category_output_directory,
                        file_name=file_name,
                    )

                    output_index += 1
                    files_written += 1
                    keep_going = True

                except Exception as error:
                    files_failed += 1
                    print(f"[FAIL] {category.folder} aug {plan.source_path} : {error}")

        if files_written < target_count_per_category:
            max_possible = len(plans) * len(plans[0].transforms)
            print(
                f"[WARN] {category.folder}: underfilled "
                f"(written={files_written}, target={target_count_per_category}, "
                f"valid_sources={len(valid_source_paths)}, "
                f"transforms_per_source={len(plans[0].transforms)}, "
                f"max_possible={max_possible}, failed={files_failed})"
            )
        else:
            print(
                f"[OK] {category.folder}: padded to target "
                f"(written={files_written}, target={target_count_per_category}, failed={files_failed})"
            )

        total_files_written += files_written
        total_files_failed += files_failed

    print(
        f"[DONE] pp_train_balance_lossless_with_jitter | "
        f"seen={total_files_seen} "
        f"written={total_files_written} "
        f"failed={total_files_failed} "
        f"skipped_categories={total_categories_skipped}"
    )
