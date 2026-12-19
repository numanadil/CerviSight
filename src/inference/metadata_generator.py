"""
=========================================================
Metadata Generator

Cervical Cancer VIA Scoring Framework

Generates metadata.csv compatible with the
training dataset.
=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List
import logging

import pandas as pd

from src.inference.predictor import PredictionResult


# ==========================================================
# Logger
# ==========================================================

logger = logging.getLogger(__name__)


# ==========================================================
# Metadata Row
# ==========================================================

@dataclass
class MetadataRow:
    """
    Represents one row of metadata.csv.
    """

    case_id: str
    original_case: str
    original_pre: str
    original_post: str
    pre_image: str
    post_image: str
    class_: str
    acetowhite_intensity: int
    lesion_margin: int
    lesion_size: int
    scj_tz_involvement: int
    surface_aw_lesion: int
    contact_bleeding: int
    total_score: int
    final_class: int
    overall_confidence: float

# ==========================================================
# Metadata Generator
# ==========================================================

class MetadataGenerator:
    """
    Creates metadata.csv for processed dataset.
    """

    def __init__(self):
        self.rows: List[MetadataRow] = []

        logger.info(
            "MetadataGenerator initialized."
        )

# ==========================================================
# Row Creation
# ==========================================================

    def create_row(
        self,
        case_id: str,
        original_case: str,
        original_pre: str,
        original_post: str,
        pre_image: str,
        post_image: str,
        prediction: PredictionResult
    ) -> MetadataRow:
        """
        Create one metadata row from a prediction.
        """

        if prediction.final_class == 0:
            class_name = "negative"
        else:
            class_name = "positive"

        return MetadataRow(
            case_id=case_id,
            original_case=original_case,
            original_pre=original_pre,
            original_post=original_post,
            pre_image=pre_image,
            post_image=post_image,
            class_=class_name,
            acetowhite_intensity=prediction.acetowhite.prediction,
            lesion_margin=prediction.lesion_margin.prediction,
            lesion_size=prediction.lesion_size.prediction,
            scj_tz_involvement=prediction.scj.prediction,
            surface_aw_lesion=prediction.surface_lesion.prediction,
            contact_bleeding=prediction.contact_bleeding.prediction,
            total_score=prediction.total_score,
            final_class=prediction.final_class,
            overall_confidence=prediction.overall_confidence
        )

# ==========================================================
# Row Management
# ==========================================================

    def add_row(
        self,
        row: MetadataRow
    ) -> None:
        """
        Add one metadata row.
        """

        self.rows.append(row)

        logger.debug(
            f"Added case: {row.case_id}"
        )

# ==========================================================
# DataFrame
# ==========================================================

    def to_dataframe(
        self
    ) -> pd.DataFrame:
        """
        Convert metadata rows to DataFrame.
        """
        dataframe = pd.DataFrame(
            [asdict(row) for row in self.rows]
        )

        if dataframe.empty:
            return dataframe

        dataframe.rename(
            columns={
                "class_": "class"
            },
            inplace=True
        )
        return dataframe

# ==========================================================
# Export
# ==========================================================

    def save_csv(
        self,
        output_path: Path
    ) -> None:
        """
        Save metadata.csv.
        """
        dataframe = self.to_dataframe()

        dataframe.to_csv(
            output_path,
            index=False
        )

        logger.info(
            f"Metadata saved to:\n{output_path}"
        )

# ==========================================================
# Summary
# ==========================================================

    def summary(
        self
    ) -> None:
        """
        Display metadata summary.
        """
        print("=" * 60)
        print("Metadata Summary")
        print("=" * 60)
        print(f"Total Rows : {len(self.rows)}")

        if self.rows:
            dataframe = self.to_dataframe()
            print()
            print(dataframe.head())
        print("=" * 60)