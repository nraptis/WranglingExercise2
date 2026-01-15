# main.py

from __future__ import annotations
from pathlib import Path
from category import Category, CategoryMapping
from pp_center_crop import pp_center_crop
from pp_split import pp_split
from pp_train_balance_lossless_with_jitter import pp_train_balance_lossless_with_jitter
from pp_category_merge_and_rename import pp_category_merge_and_rename

# -------------------------------------------------------------------------
# Preprocessing toggles
# -------------------------------------------------------------------------

DO_CENTER_CROP = True

DO_SPLIT_TRINARY = True
DO_SPLIT_LEUKEMIA = True

DO_BALANCE_TRINARY = True
DO_BALANCE_LEUKEMIA = True

DO_MERGE_TRINARY = True
DO_MERGE_LEUKEMIA = True

BALANCE_TARGET_PER_CATEGORY = 3000

ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"]

CATEGORIES_INITIAL: list[Category] = [
    # --- Malignant / Leukemia-related ---
    Category(name="Hairy Cell", folder="hairy_cell"),
    Category(name="Myeloblast", folder="myeloblast"),
    Category(name="Neoplastic Lymphocyte", folder="lymphocyte_neoplastic"),

    # --- Precursor / Suspicious ---
    Category(name="Atypical Promyelocyte", folder="promyelocyte_atypical"),
    Category(name="Normoblast", folder="normoblast"),

    # --- Mature / Reactive / Benign Hematopoietic Cells ---
    Category(name="Basophil", folder="basophil"),
    Category(name="Eosinophil", folder="eosinophil"),
    Category(name="Lymphocyte", folder="lymphocyte"),
    Category(name="Large Granular Lymphocyte", folder="lymphocyte_large_granular"),
    Category(name="Reactive Lymphocyte", folder="lymphocyte_reactive"),
    Category(name="Metamyelocyte", folder="metamyelocyte"),
    Category(name="Myelocyte", folder="myelocyte"),
    Category(name="Monocyte", folder="monocyte"),
    Category(name="Band Neutrophil", folder="neutrophil_band"),
    Category(name="Segmented Neutrophil", folder="neutrophil_segmented"),
    Category(name="Plasma Cell", folder="plasma_cell"),
    Category(name="Promyelocyte", folder="promyelocyte"),

    # --- Artifact / Non-diagnostic ---
    Category(name="Smudge Cell", folder="smudge_cell"),
]


def main() -> None:
    print("rock and roll, baby")

    # -------------------------------------------------------------------------
    # Stage directories
    # -------------------------------------------------------------------------

    directory_categories_base = "stage_00_original"
    directory_categories_center_cropped = "stage_10_cropped_center"

    # Step 2: Split happens on the *unmerged* categories
    directory_split_trinary_train = "stage_20_split_trinary_train"
    directory_split_trinary_val = "stage_21_split_trinary_val"
    directory_split_trinary_test = "stage_22_split_trinary_test"

    directory_split_leukemia_train = "stage_23_split_leukemia_train"
    directory_split_leukemia_val = "stage_24_split_leukemia_val"
    directory_split_leukemia_test = "stage_25_split_leukemia_test"

    # Step 3: Balance to 3000 (still unmerged)
    directory_balanced_trinary_train = "stage_30_balanced_trinary_train"
    directory_balanced_leukemia_train = "stage_31_balanced_leukemia_train"

    # Step 4: Category merge (applied to balanced train + unbalanced val/test)
    directory_merged_trinary_train = "stage_40_merged_trinary_train"
    directory_merged_trinary_val = "stage_41_merged_trinary_val"
    directory_merged_trinary_test = "stage_42_merged_trinary_test"

    directory_merged_leukemia_train = "stage_43_merged_leukemia_train"
    directory_merged_leukemia_val = "stage_44_merged_leukemia_val"
    directory_merged_leukemia_test = "stage_45_merged_leukemia_test"

    # -------------------------------------------------------------------------
    # Step 1: Center crop
    # -------------------------------------------------------------------------

    if DO_CENTER_CROP:
        pp_center_crop(
            categories=CATEGORIES_INITIAL,
            size=90,
            directory_input=directory_categories_base,
            directory_output=directory_categories_center_cropped,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    # ---- Category lookup table (folder -> Category) ----
    category_table: dict[str, Category] = {category.folder: category for category in CATEGORIES_INITIAL}
    if len(category_table) != len(CATEGORIES_INITIAL):
        raise ValueError("Duplicate folder detected in CATEGORIES_INITIAL.")

    # -------------------------------------------------------------------------
    # Merge mappings
    # -------------------------------------------------------------------------

    category_mappings_trinary: list[CategoryMapping] = [
        CategoryMapping(
            name="malignant",
            original_categories=[
                category_table["hairy_cell"],
                category_table["myeloblast"],
                category_table["lymphocyte_neoplastic"],
                category_table["promyelocyte_atypical"],
                category_table["normoblast"],
            ],
        ),
        CategoryMapping(
            name="benign",
            original_categories=[
                category_table["basophil"],
                category_table["eosinophil"],
                category_table["lymphocyte"],
                category_table["lymphocyte_large_granular"],
                category_table["lymphocyte_reactive"],
                category_table["metamyelocyte"],
                category_table["myelocyte"],
                category_table["monocyte"],
                category_table["neutrophil_band"],
                category_table["neutrophil_segmented"],
                category_table["plasma_cell"],
                category_table["promyelocyte"],
            ],
        ),
        CategoryMapping(
            name="unclear",
            original_categories=[
                category_table["smudge_cell"],
            ],
        ),
    ]

    category_mappings_leukemia_specific: list[CategoryMapping] = [
        CategoryMapping(
            name="apl_suspicious",
            original_categories=[category_table["promyelocyte_atypical"]],
        ),
        CategoryMapping(
            name="aml_like",
            original_categories=[
                category_table["myeloblast"],
                category_table["promyelocyte_atypical"],
            ],
        ),
        CategoryMapping(
            name="cll_like_or_neoplastic_lymphoid",
            original_categories=[
                category_table["hairy_cell"],
                category_table["lymphocyte_neoplastic"],
            ],
        ),
        CategoryMapping(
            name="erythroid_nrbcs",
            original_categories=[category_table["normoblast"]],
        ),
        CategoryMapping(
            name="benign_mature_reactive",
            original_categories=[
                category_table["basophil"],
                category_table["eosinophil"],
                category_table["lymphocyte"],
                category_table["lymphocyte_large_granular"],
                category_table["lymphocyte_reactive"],
                category_table["metamyelocyte"],
                category_table["myelocyte"],
                category_table["monocyte"],
                category_table["neutrophil_band"],
                category_table["neutrophil_segmented"],
                category_table["plasma_cell"],
                category_table["promyelocyte"],
            ],
        ),
        CategoryMapping(
            name="unclear_artifact_smudge",
            original_categories=[category_table["smudge_cell"]],
        ),
    ]

    # -------------------------------------------------------------------------
    # Step 2: Split train / val / test (UNMERGED categories)
    #   Loud failure if the expected upstream stage is missing.
    # -------------------------------------------------------------------------

    directory_for_split = (
        directory_categories_center_cropped
        if DO_CENTER_CROP
        else directory_categories_base
    )

    split_input_path = Path(directory_for_split).resolve()
    if not split_input_path.exists():
        raise FileNotFoundError(
            f"Split input directory missing: {split_input_path}\n"
            f"DO_CENTER_CROP={DO_CENTER_CROP} so expected split input is "
            f"{'center-cropped stage' if DO_CENTER_CROP else 'original stage'}.\n"
            f"Fix: run the required upstream step(s) or toggle DO_CENTER_CROP accordingly."
        )

    if DO_SPLIT_TRINARY:
        pp_split(
            categories=CATEGORIES_INITIAL,
            directory_input=directory_categories_center_cropped,
            directory_output_train=directory_split_trinary_train,
            directory_output_val=directory_split_trinary_val,
            directory_output_test=directory_split_trinary_test,
            split_ratio_train=0.80,
            split_ratio_val=0.10,
            split_ratio_test=0.10,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    if DO_SPLIT_LEUKEMIA:
        pp_split(
            categories=CATEGORIES_INITIAL,
            directory_input=directory_categories_center_cropped,
            directory_output_train=directory_split_leukemia_train,
            directory_output_val=directory_split_leukemia_val,
            directory_output_test=directory_split_leukemia_test,
            split_ratio_train=0.80,
            split_ratio_val=0.10,
            split_ratio_test=0.10,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    # -------------------------------------------------------------------------
    # Step 3: Balance TRAIN to 3000 (UNMERGED categories)
    # -------------------------------------------------------------------------

    if DO_BALANCE_TRINARY:
        pp_train_balance_lossless_with_jitter(
            categories=CATEGORIES_INITIAL,
            directory_input_train=directory_split_trinary_train,
            directory_output_train_balanced=directory_balanced_trinary_train,
            target_count_per_category=BALANCE_TARGET_PER_CATEGORY,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    if DO_BALANCE_LEUKEMIA:
        pp_train_balance_lossless_with_jitter(
            categories=CATEGORIES_INITIAL,
            directory_input_train=directory_split_leukemia_train,
            directory_output_train_balanced=directory_balanced_leukemia_train,
            target_count_per_category=BALANCE_TARGET_PER_CATEGORY,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    # -------------------------------------------------------------------------
    # Step 4: Merge categories LAST
    #   - Apply to: balanced TRAIN + original VAL/TEST
    # -------------------------------------------------------------------------

    if DO_MERGE_TRINARY:
        # train (balanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_trinary,
            directory_input=directory_balanced_trinary_train if DO_BALANCE_TRINARY else directory_split_trinary_train,
            directory_output=directory_merged_trinary_train,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        # val (unbalanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_trinary,
            directory_input=directory_split_trinary_val,
            directory_output=directory_merged_trinary_val,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        # test (unbalanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_trinary,
            directory_input=directory_split_trinary_test,
            directory_output=directory_merged_trinary_test,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    if DO_MERGE_LEUKEMIA:
        # train (balanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_leukemia_specific,
            directory_input=directory_balanced_leukemia_train if DO_BALANCE_LEUKEMIA else directory_split_leukemia_train,
            directory_output=directory_merged_leukemia_train,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        # val (unbalanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_leukemia_specific,
            directory_input=directory_split_leukemia_val,
            directory_output=directory_merged_leukemia_val,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        # test (unbalanced)
        pp_category_merge_and_rename(
            category_mappings=category_mappings_leukemia_specific,
            directory_input=directory_split_leukemia_test,
            directory_output=directory_merged_leukemia_test,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )


if __name__ == "__main__":
    main()

# end of main.py
