"""
=========================================================
Pair Discovery

Discovers paired VIA images from IARC dataset.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import logging

logger = logging.getLogger(__name__)


# ==========================================================
# Dataclass
# ==========================================================

@dataclass
class ImagePair:
    """
    Represents one VIA case.
    """

    case_name: str
    case_number: int
    original_pre_name: str
    original_post_name: str
    pre_image_path: Path
    post_image_path: Path

class PairDiscovery:
    """
    Discovers paired VIA images.

    Assumption

    Pre image  -> filename ends with 0

    Post image -> filename ends with 1
    """

    VALID_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff"
    }

    def __init__(
        self,
        root_directory
    ):

        self.root_directory = Path(root_directory)

        if not self.root_directory.exists():
            raise FileNotFoundError(
                self.root_directory
            )

        logger.info(
            "PairDiscovery initialized."
        )

        # ======================================================
    # Discover Single Case
    # ======================================================

    def _discover_case(
        self,
        case_directory: Path
    ) -> ImagePair:

        pre_image = None
        post_image = None

        for file in case_directory.iterdir():

            if not file.is_file():
                continue

            if file.suffix.lower() not in self.VALID_EXTENSIONS:
                continue

            stem = file.stem

            if stem.endswith("0"):
                pre_image = file

            elif stem.endswith("1"):
                post_image = file

        if pre_image is None:

            raise FileNotFoundError(
                f"Pre image not found in {case_directory}"
            )

        if post_image is None:

            raise FileNotFoundError(
                f"Post image not found in {case_directory}"
            )

        case_name = case_directory.name

        case_number = int(
            case_name.replace(
                "Case",
                ""
            ).strip()
        )

        return ImagePair(
            case_name=case_name,
            case_number=case_number,
            original_pre_name=pre_image.name,
            original_post_name=post_image.name,
            pre_image_path=pre_image,
            post_image_path=post_image
        )

        # ======================================================
    # Discover All Cases
    # ======================================================

    def discover(self) -> List[ImagePair]:

        pairs = []

        case_directories = sorted(
            [
                d
                for d in self.root_directory.iterdir()
                if d.is_dir()
            ],

            key=lambda d: int(
                d.name.replace(
                    "Case",
                    ""
                ).strip()
            )
        )

        for directory in case_directories:

            try:
                pair = self._discover_case(
                    directory
                )
                pairs.append(pair)

            except Exception as e:
                logger.warning(
                    f"{directory.name}: {e}"
                )

        logger.info(
            f"Discovered {len(pairs)} valid cases."
        )
        return pairs

        # ======================================================
    # Summary
    # ======================================================

    def summary(self):

        pairs = self.discover()

        print("=" * 60)
        print("Pair Discovery Summary")
        print("=" * 60)
        print(f"Cases : {len(pairs)}")

        if pairs:
            print("\nFirst Case\n")
            print(pairs[0])
            print("\nLast Case\n")
            print(pairs[-1])
        print("=" * 60)