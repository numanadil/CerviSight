"""
==========================================================
Base Module

Common utilities shared across the framework.

==========================================================
"""

from pathlib import Path
from datetime import datetime
import json


class BaseModule:

    def __init__(self, config):

        self.config = config

        # ==================================================
        # Root Experiment Folder
        # ==================================================

        self.experiment_dir = config.EXPERIMENT_DIR

        self.experiment_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ==================================================
        # Standard Output Folders
        # ==================================================

        self.checkpoint_dir = self._create_dir("checkpoints")

        self.metric_dir = self._create_dir("metrics")

        self.plot_dir = self._create_dir("plots")

        self.prediction_dir = self._create_dir("predictions")

        self.report_dir = self._create_dir("reports")

        self.log_dir = self._create_dir("logs")

    def _create_dir(self, folder_name):

        directory = self.experiment_dir / folder_name

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        return directory

    def save_json(self, data, filepath):

        with open(filepath, "w") as f:

            json.dump(
                data,
                f,
                indent=4
            )

    def load_json(self, filepath):

        with open(filepath, "r") as f:

            return json.load(f)

    def save_text(self, text, filepath):

        with open(filepath, "w") as f:

            f.write(text)


    def timestamp(self):

        return datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    def log(self, message):

        print(
            f"[{self.timestamp()}] {message}"
        )

    def summary(self):

        print("=" * 70)

        print(self.__class__.__name__)

        print("=" * 70)

        print("Experiment :", self.experiment_dir)

        print("Plots      :", self.plot_dir)

        print("Metrics    :", self.metric_dir)

        print("Reports    :", self.report_dir)

        print("Prediction :", self.prediction_dir)

        print("Checkpoint :", self.checkpoint_dir)

        print("Logs       :", self.log_dir)

        print("=" * 70)