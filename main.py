# main.py

from pathlib import Path
from typing import List, Tuple
from pathlib import Path
from typing import Dict, List, Union, Tuple, Optional
from PIL import Image
import numpy as np
from category import Category, CategoryMapping
from image_utils import load_image_rgb, save_image_png_local

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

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

    directory_categories_base = "Step A - [Base Data]"

    directory_categories_center_cropped = "Step B - [Center Cropped]"
    directory_categories_deduplicated = "Step C - [Deduplicated]"
    directory_categories_duplicates = "Step C - [Duplicates]"

    directory_categories_merged_trinary = "Step D-A - [Merged Trinary]"
    directory_categories_merged_leukemia_specific = "Step D-B - [Merged Leukemia]"
    directory_categories_merged_blasts = "Step D-C - [Merged Blasts]"

    directory_test_trinary = "Step E-A - [Trinary Test]"
    directory_train_trinary = "Step E-A - [Trinary Train]"
    
    directory_test_leukemia = "Step E-B - [Leukemia Test]"
    directory_train_leukemia = "Step E-B - [Leukemia Train]"
    
    directory_test_merged_blasts = "Step E-C - [Blasts Merged Test]"
    directory_train_merged_blasts = "Step E-C - [Blasts Merged Train]"
    

    # --- sanity check: image_utils load + save ---

    example_image = (
        "/Users/naraptis/Desktop/WranglingExercise2/"
        "[[ Step A - Original Data]]/eosinophil/eosinophil_2421.jpg"
    )

    img = load_image_rgb(example_image)

    save_image_png_local(
        image=img,
        subdirectory="junk_a/junk_b/junk_c",
        file_name="my_name",
    )

    print("✔ image_utils load/save sanity check complete")



if __name__ == "__main__":
    main()


# end of main.py