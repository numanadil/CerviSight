"""
==========================================================
Experiment Metadata
==========================================================
"""

import datetime
from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass(slots=True)
class ExperimentMetadata:
    """
    Immutable metadata describing an experiment.
    """

    experiment_name: str
    experiment_dir: Path

    backbone: str
    optimizer: str
    scheduler: str

    image_size: int
    batch_size: int
    epochs: int

    seed: int

    gpu: str = field(
        default_factory=lambda: (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
    )
    pytorch_version: str = field(default_factory=lambda: torch.__version__)
    cuda_version: str = field(
        default_factory=lambda: (
            torch.version.cuda if torch.cuda.is_available() else "None"
        )
    )

    date: str = field(
        default_factory=lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )