"""
=========================================================
Inferencer

Cervical Cancer VIA Scoring Framework

Runs inference on an entire dataset.

Pipeline

PairDiscovery
        ↓
Predictor
        ↓
ImageProcessor
        ↓
MetadataGenerator

=========================================================
"""

from __future__ import annotations

from pathlib import Path
import shutil
import logging

from src.inference.predictor import Predictor
from src.inference.image_processor import ImageProcessor
from src.inference.metadata_generator import MetadataGenerator
from src.inference.pair_discovery import PairDiscovery


logger = logging.getLogger(__name__)


class Inferencer:
    """
    Complete inference pipeline.

    Processes an entire dataset and generates

        • processed images
        • metadata.csv
    """

    def __init__(
        self,
        checkpoint_path,
        input_directory,
        output_directory
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.input_directory = Path(input_directory)
        self.output_directory = Path(output_directory)

        self.image_directory = (
            self.output_directory
            / "images"
        )

        self.image_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------------------------
        # Counters
        # --------------------------------------------------

        self.negative_counter = 0
        self.positive_counter = 0
        self.total_cases = 0
        self.processed_cases = 0
        self.failed_cases = 0

        # --------------------------------------------------
        # Components
        # --------------------------------------------------

        self.discovery = PairDiscovery(
            self.input_directory
        )

        self.predictor = Predictor(
            checkpoint_path=self.checkpoint_path
        )

        self.processor = ImageProcessor(output_directory=self.image_directory)
        self.metadata = MetadataGenerator()

        logger.info(
            "Inferencer initialized."
        )

# ==========================================================
# Counter Management
# ==========================================================

    def _next_negative_index(self) -> int:
        """
        Returns the next negative image index.
        """

        self.negative_counter += 1
        return self.negative_counter


    def _next_positive_index(self) -> int:
        """
        Returns the next positive image index.
        """

        self.positive_counter += 1
        return self.positive_counter

# ==========================================================
# Filename Generation
# ==========================================================

    def _generate_filenames(
        self,
        final_class: int
    ):
        """
        Generate processed image filenames.

        Returns
        -------
        (pre_filename, post_filename)
        """

        if final_class == 0:
            index = self._next_negative_index()
            prefix = "negative"

        else:
            index = self._next_positive_index()
            prefix = "positive"

        pre_filename = (
            f"{prefix}_pre_{index:03d}.png"
        )

        post_filename = (
            f"{prefix}_post_{index:03d}.png"
        )

        return (
            pre_filename,
            post_filename
        )

# ==========================================================
# Case ID
# ==========================================================

    def _generate_case_id(
        self,
        pair
    ):
        """
        Returns metadata case id.

        """

        return f"{pair.case_number:03d}"

# ==========================================================
# Process One Case
# ==========================================================

    def _process_case(
        self,
        pair
    ):
        """
        Process one VIA case.
        """

        logger.info(
            f"Processing {pair.case_name}"
        )

        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        prediction = self.predictor.predict(
            pre_image=pair.pre_image_path,
            post_image=pair.post_image_path
        )

        # --------------------------------------------------
        # Generate filenames
        # --------------------------------------------------

        pre_filename, post_filename = (
            self._generate_filenames(
                prediction.final_class
            )
        )

        # --------------------------------------------------
        # Process & Save Images
        # --------------------------------------------------

        self.processor.process_and_save(
            pre_image_path=pair.pre_image_path,
            post_image_path=pair.post_image_path,
            pre_filename=pre_filename,
            post_filename=post_filename
        )

        # --------------------------------------------------
        # Metadata
        # --------------------------------------------------

        row = self.metadata.create_row(
            case_id=self._generate_case_id(pair),
            original_case=pair.case_name,
            original_pre=pair.original_pre_name,
            original_post=pair.original_post_name,
            pre_image=pre_filename,
            post_image=post_filename,
            prediction=prediction
        )

        self.metadata.add_row(row)
        self.processed_cases += 1

# ==========================================================
# Run Inference
# ==========================================================

    def run(self):
        """
        Run inference on all discovered cases.
        """

        logger.info("Starting inference...")
        pairs = self.discovery.discover()
        self.total_cases = len(pairs)

        for pair in pairs:

            try:
                self._process_case(pair)

            except Exception as e:
                logger.exception(
                    f"Failed processing {pair.case_name}: {e}"
                )
                self.failed_cases += 1

        metadata_path = (
            self.output_directory
            / "metadata.csv"
        )

        self.metadata.save_csv(
            metadata_path
        )

        self.summary()

# ==========================================================
# Summary
# ==========================================================

    def summary(self):
        """
        Print inference summary.
        """

        print("=" * 60)
        print("Inference Summary")
        print("=" * 60)

        print(f"Total Cases      : {self.total_cases}")
        print(f"Processed Cases  : {self.processed_cases}")
        print(f"Failed Cases     : {self.failed_cases}")
        print(f"Negative Images  : {self.negative_counter}")
        print(f"Positive Images  : {self.positive_counter}")

        print()

        print(
            f"Metadata File : "
            f"{self.output_directory / 'metadata.csv'}"
        )

        print(
            f"Images Folder : "
            f"{self.image_directory}"
        )

        print("=" * 60)
