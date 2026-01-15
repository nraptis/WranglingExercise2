# main.py

from category import Category, CategoryMapping
from pp_center_crop import pp_center_crop
from pp_category_merge_and_rename import pp_category_merge_and_rename
from pp_split import pp_split
from pp_train_balance_lossless import pp_train_balance_lossless

# -------------------------------------------------------------------------
# Preprocessing toggles
# -------------------------------------------------------------------------

DO_CENTER_CROP = False

DO_MERGE_TRINARY = False
DO_MERGE_LEUKEMIA = False

DO_SPLIT_AND_BALANCE_TRINARY = True
DO_SPLIT_AND_BALANCE_LEUKEMIA = True

ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"]

CATEGORIES_INITIAL: list[Category] = [
    # --- Malignant / Leukemia-related ---
    Category(name="Hairy Cell", folder="hairy_cell"),  # B-cell leukemia (indolent lymphoid malignancy)
    Category(name="Myeloblast", folder="myeloblast"),  # Acute leukemia precursor (AML-spectrum)
    Category(name="Neoplastic Lymphocyte", folder="lymphocyte_neoplastic"),  # Circulating malignant lymphoid cells

    # --- Precursor / Suspicious (context-dependent malignant risk) ---
    Category(name="Atypical Promyelocyte", folder="promyelocyte_atypical"),  # Abnormal promyelocytes, APL/AML concern depending on context
    Category(name="Normoblast", folder="normoblast"),  # Nucleated RBCs, stress or marrow infiltration signal

    # --- Mature / Reactive / Benign Hematopoietic Cells ---
    Category(name="Basophil", folder="basophil"),  # Mature granulocyte, usually benign/reactive
    Category(name="Eosinophil", folder="eosinophil"),  # Allergy/parasitic/reactive granulocyte
    Category(name="Lymphocyte", folder="lymphocyte"),  # Normal mature lymphocyte
    Category(name="Large Granular Lymphocyte", folder="lymphocyte_large_granular"),  # Cytotoxic lymphocyte, reactive or clonal
    Category(name="Reactive Lymphocyte", folder="lymphocyte_reactive"),  # Immune-activated lymphocyte (non-neoplastic)
    Category(name="Metamyelocyte", folder="metamyelocyte"),  # Myeloid maturation stage, left shift/reactive
    Category(name="Myelocyte", folder="myelocyte"),  # Immature myeloid cell, reactive vs marrow stress
    Category(name="Monocyte", folder="monocyte"),  # Mature myeloid cell, inflammatory/reactive
    Category(name="Band Neutrophil", folder="neutrophil_band"),  # Immature neutrophil, left shift
    Category(name="Segmented Neutrophil", folder="neutrophil_segmented"),  # Normal mature neutrophil
    Category(name="Plasma Cell", folder="plasma_cell"),  # Antibody-secreting cell, reactive vs plasma cell dyscrasia
    Category(name="Promyelocyte", folder="promyelocyte"),  # Early myeloid precursor, usually benign maturation

    # --- Artifact / Non-diagnostic ---
    Category(name="Smudge Cell", folder="smudge_cell"),  # Fragile lymphocyte artifact from smear preparation
]

def main():
    print("rock and roll, baby")

    directory_categories_base = "stage_00_original"

    directory_categories_center_cropped = "stage_10_cropped_center"


    directory_categories_merged_trinary = "stage_20_merged_trinary"
    directory_categories_merged_leukemia_specific = "stage_21_merged_leukemia"


    # --- Trinary split ---
    directory_train_trinary = "stage_30_split_trinary_train"
    directory_val_trinary   = "stage_31_split_trinary_val"
    directory_test_trinary  = "stage_32_split_trinary_test"
    directory_train_trinary_balanced  = "stage_33_split_trinary_train_balanced"

    # --- Leukemia-specific split ---
    directory_train_leukemia = "stage_34_split_leukemia_train"
    directory_val_leukemia   = "stage_35_split_leukemia_val"
    directory_test_leukemia  = "stage_36_split_leukemia_test"
    directory_train_leukemia_balanced = "stage_37_split_leukemia_train_balanced"



    if DO_CENTER_CROP:
        pp_center_crop(
            CATEGORIES_INITIAL,
            90,
            directory_categories_base,
            directory_categories_center_cropped,
            list(ALLOWED_EXTENSIONS),
        )

    # ---- Category lookup table (folder -> Category) ----
    category_table: dict[str, Category] = {category.folder: category for category in CATEGORIES_INITIAL}

    if len(category_table) != len(CATEGORIES_INITIAL):
        raise ValueError("Duplicate folder detected in CATEGORIES_INITIAL.")

    # -------------------------------------------------------------------------
    # Step C-A: Trinary merge (malignant / benign / unclear)
    # -------------------------------------------------------------------------

    category_mappings_trinary: list[CategoryMapping] = [
        CategoryMapping(
            name="malignant",
            original_categories=[
                # Leukemia / malignant-ish buckets in *your current CATEGORIES_INITIAL*
                category_table["hairy_cell"],
                category_table["myeloblast"],
                category_table["lymphocyte_neoplastic"],
                category_table["promyelocyte_atypical"],
                category_table["normoblast"],  # context dependent, but keep out of benign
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
                # Your only explicit artifact-like bucket in CATEGORIES_INITIAL
                category_table["smudge_cell"],
            ],
        ),
    ]

    if DO_MERGE_TRINARY:
        pp_category_merge_and_rename(
            category_mappings=category_mappings_trinary,
            directory_input=directory_categories_center_cropped,
            directory_output=directory_categories_merged_trinary,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )


    # -------------------------------------------------------------------------
    # Step C-B: Leukemia-specific merge (more granular malignant buckets)
    # -------------------------------------------------------------------------

    category_mappings_leukemia_specific: list[CategoryMapping] = [
        # High urgency / APL-ish suspicion signal
        CategoryMapping(
            name="apl_suspicious",
            original_categories=[
                category_table["promyelocyte_atypical"],
            ],
        ),

        # AML-ish (broad)
        CategoryMapping(
            name="aml_like",
            original_categories=[
                category_table["myeloblast"],
                category_table["promyelocyte_atypical"],
            ],
        ),

        # CLL / indolent lymphoid malignancy-ish
        CategoryMapping(
            name="cll_like_or_neoplastic_lymphoid",
            original_categories=[
                category_table["hairy_cell"],
                category_table["lymphocyte_neoplastic"],
            ],
        ),

        # Erythroid stress / marrow involvement signal (not leukemia by itself)
        CategoryMapping(
            name="erythroid_nrbcs",
            original_categories=[
                category_table["normoblast"],
            ],
        ),

        # Negative class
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
            original_categories=[
                category_table["smudge_cell"],
            ],
        ),
    ]

    if DO_MERGE_LEUKEMIA:
        pp_category_merge_and_rename(
            category_mappings=category_mappings_leukemia_specific,
            directory_input=directory_categories_center_cropped,
            directory_output=directory_categories_merged_leukemia_specific,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    # -------------------------------------------------------------------------
    # Derived categories for split steps
    # -------------------------------------------------------------------------

    categories_trinary: list[Category] = [
        Category.with_mapping(mapping)
        for mapping in category_mappings_trinary
    ]

    categories_leukemia: list[Category] = [
        Category.with_mapping(mapping)
        for mapping in category_mappings_leukemia_specific
    ]

    # -------------------------------------------------------------------------
    # Step D: Split train / val / test
    # -------------------------------------------------------------------------

    if DO_SPLIT_AND_BALANCE_TRINARY:
        pp_split(
            categories=categories_trinary,
            directory_input=directory_categories_merged_trinary,
            directory_output_train=directory_train_trinary,
            directory_output_val=directory_val_trinary,
            directory_output_test=directory_test_trinary,
            split_ratio_train=0.80,
            split_ratio_val=0.10,
            split_ratio_test=0.10,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        pp_train_balance_lossless(
            categories=categories_trinary,
            directory_input_train=directory_train_trinary,
            directory_output_train_balanced=directory_train_trinary_balanced,
            target_count_per_category=5000,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

    if DO_SPLIT_AND_BALANCE_LEUKEMIA:
        pp_split(
            categories=categories_leukemia,
            directory_input=directory_categories_merged_leukemia_specific,
            directory_output_train=directory_train_leukemia,
            directory_output_val=directory_val_leukemia,
            directory_output_test=directory_test_leukemia,
            split_ratio_train=0.80,
            split_ratio_val=0.10,
            split_ratio_test=0.10,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )

        pp_train_balance_lossless(
            categories=categories_leukemia,
            directory_input_train=directory_train_leukemia,
            directory_output_train_balanced=directory_train_leukemia_balanced,
            target_count_per_category=5000,
            random_seed=1337,
            allowed_extensions=list(ALLOWED_EXTENSIONS),
        )





if __name__ == "__main__":
    main()


# end of main.py