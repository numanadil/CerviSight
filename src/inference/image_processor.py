"""
=========================================================
Image Processor

Cervical Cancer VIA Scoring Framework

Preprocesses paired VIA images and saves them
as processed PNG images for inference and dataset creation.
=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import logging

import cv2
import numpy as np

from src.preprocessing.preprocessor import CervixPreprocessor


# ==========================================================
# Logger
# ==========================================================

logger = logging.getLogger(__name__)


# ==========================================================
# Dataclasses
# ==========================================================

@dataclass
class ProcessedImagePair:
    """
    Represents a processed pre/post VIA image pair.
    """

    pre_image: np.ndarray
    post_image: np.ndarray

    pre_filename: str
    post_filename: str

    pre_output_path: Path
    post_output_path: Path


# ==========================================================
# Image Processor
# ==========================================================

class ImageProcessor:
    """
    Handles preprocessing and saving of paired VIA images.

    Responsibilities
    ----------------
    - Preprocess images
    - Convert to PNG
    - Generate filenames
    - Save processed images
    """

    def __init__(
        self,
        output_directory: Path,
        image_size: int = 512
    ):

        self.output_directory = Path(output_directory)

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.preprocessor = CervixPreprocessor(
            target_size=image_size
        )

        logger.info(
            "ImageProcessor initialized."
        )

# ==========================================================
# Image Processing
# ==========================================================

    def _process_image(
        self,
        image_path: Path
    ) -> np.ndarray:
        """
        Preprocess a single VIA image.

        Parameters
        ----------
        image_path : Path

        Returns
        -------
        np.ndarray
            Processed image (BGR).
        """

        logger.debug(
            f"Processing image: {image_path}"
        )

        image = self.preprocessor.process_image(
            image_path
        )

        return image


# ==========================================================
# Pair Processing
# ==========================================================

    def process_pair(
        self,
        pre_image_path: Path,
        post_image_path: Path,
        pre_filename: str,
        post_filename: str
    ) -> ProcessedImagePair:
        """
        Preprocess a paired VIA case.

        Parameters
        ----------
        pre_image_path : Path
        post_image_path : Path
        pre_filename : str
        post_filename : str

        Returns
        -------
        ProcessedImagePair
        """

        logger.info(
            f"Processing pair:\n"
            f"Pre : {pre_image_path.name}\n"
            f"Post: {post_image_path.name}"
        )

        pre_image = self._process_image(
            pre_image_path
        )

        post_image = self._process_image(
            post_image_path
        )

        pre_output = self.output_directory / pre_filename
        post_output = self.output_directory / post_filename

        return ProcessedImagePair(
            pre_image=pre_image,
            post_image=post_image,
            pre_filename=pre_filename,
            post_filename=post_filename,
            pre_output_path=pre_output,
            post_output_path=post_output
        )

# ==========================================================
# Saving
# ==========================================================

    def _save_image(
        self,
        image: np.ndarray,
        output_path: Path
    ) -> None:
        """
        Save processed image.
        """

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:

            raise IOError(
                f"Unable to save image:\n{output_path}"
            )


    def save_pair(
        self,
        pair: ProcessedImagePair
    ) -> None:
        """
        Save processed pre/post images.
        """

        logger.info(
            f"Saving processed pair:\n"
            f"{pair.pre_filename}\n"
            f"{pair.post_filename}"
        )

        self._save_image(

            pair.pre_image,

            pair.pre_output_path

        )

        self._save_image(

            pair.post_image,

            pair.post_output_path

        )

        logger.info(
            "Images saved successfully."
        )

# ==========================================================
# Public API
# ==========================================================

    def process_and_save(
        self,
        pre_image_path: Path,
        post_image_path: Path,
        pre_filename: str,
        post_filename: str
    ) -> ProcessedImagePair:
        """
        Process and save a paired VIA case.
        """

        pair = self.process_pair(
            pre_image_path=pre_image_path,
            post_image_path=post_image_path,
            pre_filename=pre_filename,
            post_filename=post_filename
        )

        self.save_pair(
            pair
        )

        return pair