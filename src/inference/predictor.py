"""
=========================================================
Predictor

Cervical Cancer VIA Scoring Framework

Performs inference using a trained baseline model.
=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union
import logging

import cv2
import numpy as np

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from src.models.baseline_model import BaselineModel
from src.preprocessing.preprocessor import CervixPreprocessor


# ==========================================================
# Logger
# ==========================================================

logger = logging.getLogger(__name__)


# ==========================================================
# Dataclasses
# ==========================================================

@dataclass
class ClinicalPrediction:
    """
    Prediction for one clinical task.
    """

    prediction: int
    confidence: float
    probabilities: List[float]


@dataclass
class PredictionResult:
    """
    Complete prediction for one patient.
    """

    acetowhite: ClinicalPrediction
    lesion_margin: ClinicalPrediction
    lesion_size: ClinicalPrediction
    scj: ClinicalPrediction
    surface_lesion: ClinicalPrediction
    contact_bleeding: ClinicalPrediction
    total_score: int
    final_class: int
    overall_confidence: float
    #logits: List[float]


# ==========================================================
# Predictor
# ==========================================================

class Predictor:
    """
    Performs inference on paired VIA images.

    Pipeline

    Pre Image
        ↓
    Preprocessing
        ↓
    Tensor Conversion
        ↓
    Normalization
        ↓
    BaselineModel
        ↓
    Clinical Predictions
        ↓
    Total Score
        ↓
    Final Class
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cuda",
        image_size: int = 512,
        base_dir: Union[str, Path] = "IARC"
    ):

        self.checkpoint_path = Path(checkpoint_path)
        self.image_size = image_size
        self.device = self._setup_device(device)
        self.base_dir = Path(base_dir)

        logger.info(
            f"Using device : {self.device}"
        )

        self.model = self._build_model()

        self.preprocessor = CervixPreprocessor(
            target_size=image_size
        )

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        logger.info("Predictor initialized successfully.")

# ==========================================================
# Device
# ==========================================================

    def _setup_device(self, device: str):
        """
        Configure computation device.
        """

        if device == "cuda" and torch.cuda.is_available():
            logger.info(
                "CUDA available."
            )
            return torch.device("cuda")

        logger.warning(
            "CUDA unavailable. Using CPU."
        )
        return torch.device("cpu")

# ==========================================================
# Build Model
# ==========================================================

    def _build_model(self):
        """
        Create model and load checkpoint.
        """

        logger.info(
            "Building baseline model..."
        )

        model = BaselineModel(
            freeze_encoder=False
        )

        model.to(self.device)
        self._load_checkpoint(model)
        model.eval()

        logger.info(
            "Model ready for inference."
        )
        return model


# ==========================================================
# Load Checkpoint
# ==========================================================

    def _load_checkpoint(
        self,
        model
    ):
        """
        Load trained weights.
        """

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found:\n"
                f"{self.checkpoint_path}"
            )

        logger.info(
            f"Loading checkpoint\n"
            f"{self.checkpoint_path}"
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device
        )

        # --------------------------------------------------
        # Handles both:
        #
        # torch.save(model.state_dict())
        #
        # and
        #
        # torch.save({
        #   "model_state_dict": ...
        # })
        #
        # --------------------------------------------------

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                model.load_state_dict(
                    checkpoint["model_state_dict"]
                )

            else:
                model.load_state_dict(
                    checkpoint
                )

        else:
            model.load_state_dict(
                checkpoint
            )

        logger.info(
            "Checkpoint loaded successfully."
        )

# ==========================================================
# Image Preprocessing
# ==========================================================

    def _load_image(
        self,
        image_path: Union[str, Path]
    ) -> np.ndarray:
        """
        Load image from disk.

        Parameters
        ----------
        image_path : str or Path

        Returns
        -------
        np.ndarray
            BGR image.
        """

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Unable to read image:\n{image_path}"
            )
        return image

    def _resolve_image_path(self, image_path: Union[str, Path], case_id: Union[str, int] = None) -> Path:
        """
        Helper method to resolve image paths for IARC dataset layout.
        
        Handles filenames like "AFC0.jpg" or "AFC0" by automatically constructing
        paths like "IARC/Case 001/AFC0.jpg".
        """
        path = Path(image_path)

        # 1. Check if the path already exists directly as passed
        if path.exists():
            return path

        # Ensure .jpg extension
        filename = path.name if path.suffix else f"{path.name}.jpg"

        # 2. Extract case id if not explicitly passed (e.g., from case folder string or filename)
        if case_id is not None:
            if isinstance(case_id, int):
                case_folder = f"Case {case_id:03d}"
            else:
                case_folder = case_id if case_id.startswith("Case") else f"Case {int(case_id):03d}"
            
            resolved_path = self.base_dir / case_folder / filename
            if resolved_path.exists():
                return resolved_path

        # 3. Search for the image across case directories if direct resolution fails
        found_paths = list(self.base_dir.glob(f"Case */{filename}"))
        if found_paths:
            return found_paths[0]

        raise FileNotFoundError(
            f"Could not resolve image path for '{image_path}' under base directory '{self.base_dir}'"
        )


    def _preprocess_image(
        self,
        image_path: Union[str, Path],
        case_id: Union[str, int] = None
    ) -> torch.Tensor:
        """
        Complete preprocessing pipeline for a single image.

        Pipeline
        --------
        Original Image
            ↓
        Remove Black Border
            ↓
        Resize + Padding
            ↓
        BGR → RGB
            ↓
        Tensor
            ↓
        Normalize
            ↓
        Add Batch Dimension
        """

        # Resolve path dynamically if passed as a filename
        resolved_path = self._resolve_image_path(image_path, case_id=case_id)

        # ------------------------------------------
        # Preprocess using existing pipeline
        # ------------------------------------------

        image = self.preprocessor.process_image(resolved_path)

        # ------------------------------------------
        # BGR -> RGB
        # ------------------------------------------

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # ------------------------------------------
        # To Float Tensor
        # ------------------------------------------

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = image.permute(2, 0, 1)
        image = image / 255.0

        # ------------------------------------------
        # Normalize
        # ------------------------------------------

        image = self.normalize(image)

        # ------------------------------------------
        # Batch Dimension
        # ------------------------------------------

        image = image.unsqueeze(0)

        # ------------------------------------------
        # GPU
        # ------------------------------------------

        image = image.to(self.device)
        return image


    def _preprocess_pair(
        self,
        pre_image: Union[str, Path],
        post_image: Union[str, Path],
        case_id: Union[str, int] = None
    ):
        """
        Preprocess paired VIA images.
        """

        pre_tensor = self._preprocess_image(
            pre_image, case_id=case_id
        )

        post_tensor = self._preprocess_image(
            post_image, case_id=case_id
        )
        return pre_tensor, post_tensor

# ==========================================================
# Forward Pass
# ==========================================================

    @torch.no_grad()
    def _forward(
        self,
        pre_tensor: torch.Tensor,
        post_tensor: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        """

        outputs = self.model(
            pre_tensor,
            post_tensor
        )

        return outputs


# ==========================================================
# Prediction Extraction
# ==========================================================

    def _extract_predictions(
        self,
        outputs: Dict[str, torch.Tensor]
    ):
        """
        Convert model logits into structured predictions.
        """

        predictions = {}
        confidence_list = []

        for task in self.model.task_names:
            logits = outputs[task]

            probabilities = F.softmax(
                logits,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

            prediction = int(
                prediction.item()
            )

            confidence = float(
                confidence.item()
            )

            confidence_list.append(
                confidence
            )

            predictions[task] = ClinicalPrediction(
                prediction=prediction,
                confidence=confidence,
                probabilities=probabilities.squeeze(0).cpu().tolist()
            )

        return predictions, confidence_list


# ==========================================================
# Clinical Scoring
# ==========================================================

    def _calculate_total_score(
        self,
        predictions
    ) -> int:
        """
        Clinical total score.
        """

        return (
            predictions["acetowhite"].prediction
            +
            predictions["lesion_margin"].prediction
            +
            predictions["lesion_size"].prediction
            +
            predictions["scj"].prediction
            +
            predictions["surface_lesion"].prediction
            +
            predictions["contact_bleeding"].prediction
        )


    def _calculate_final_class(
        self,
        total_score: int
    ) -> int:
        """
        Clinical decision rule.

        0-3 -> Negative

        4-8 -> Positive

        >=9 -> Suspicious
        """

        if total_score <= 3:
            return 0

        if total_score <= 8:
            return 1

        return 2


# ==========================================================
# Public Prediction API
# ==========================================================

    @torch.no_grad()
    def predict(
        self,
        pre_image,
        post_image
    ) -> PredictionResult:
        """
        Predict one patient.
        """

        pre_tensor, post_tensor = self._preprocess_pair(
            pre_image,
            post_image
        )

        outputs = self._forward(
            pre_tensor,
            post_tensor
        )

        predictions, confidence_list = self._extract_predictions(
            outputs
        )

        total_score = self._calculate_total_score(
            predictions
        )

        final_class = self._calculate_final_class(
            total_score
        )

        overall_confidence = float(
            np.mean(confidence_list)
        )

        return PredictionResult(
            acetowhite=predictions["acetowhite"],
            lesion_margin=predictions["lesion_margin"],
            lesion_size=predictions["lesion_size"],
            scj=predictions["scj"],
            surface_lesion=predictions["surface_lesion"],
            contact_bleeding=predictions["contact_bleeding"],
            total_score=total_score,
            final_class=final_class,
            overall_confidence=overall_confidence
        )

    def summary(self):
        """
        Display predictor information.
        """

        print("=" * 60)
        print("Predictor Summary")
        print("=" * 60)
        print(f"Device        : {self.device}")
        print(f"Checkpoint    : {self.checkpoint_path}")
        print(f"Image Size    : {self.image_size}")
        print(f"Tasks         : {self.model.task_names}")
        print("=" * 60)