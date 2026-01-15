# category.py

from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Category:
    name: str
    folder: str

    @classmethod
    def with_mapping(cls, mapping: CategoryMapping) -> Category:
        """
        Create a new Category representing the output of a CategoryMapping.

        By convention:
          - name   = mapping.name
          - folder = mapping.name

        This assumes mapping.name is already folder-safe
        (e.g. 'blast', 'neutrophil_band', 'malignant').
        """
        return cls(
            name=mapping.name,
            folder=mapping.name,
        )

@dataclass(frozen=True)
class CategoryMapping:
    name: str
    original_categories: list[Category]

# end of category.py