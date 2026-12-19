"""
==========================================================
Experiment Result

Stores every output generated during an experiment.

==========================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Any

from .experiment_metadata import ExperimentMetadata

import pandas as pd
import numpy as np


@dataclass
class ExperimentResult:
    """
    Container for an entire experiment.

    This object is the central communication interface between

        Trainer
            ↓
        Evaluation
            ↓
        Plot Generator
            ↓
        Report Generator
            ↓
        Error Analyzer

    Notes
    -----
    This class should remain model agnostic.
    """

    metadata: ExperimentMetadata
    history: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    confusion_matrices: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    probabilities: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    learning_rates: list = field(default_factory=list)
    case_ids: list = field(default_factory=list)
    losses: dict = field(default_factory=dict)

    # ---------------------------------------------------
    # Number of Tasks
    # ---------------------------------------------------

    def num_tasks(self):
        """
        Returns
        -------
        int
            Number of clinical tasks.
        """

        return len(self.metrics)
    
    # ---------------------------------------------------
    # Number of evaluated patients
    # ---------------------------------------------------

    def num_cases(self) -> int:
        """
        Returns
        -------
        int
            Number of evaluated patients.
        """

        return len(self.case_ids)
    
    # =====================================================
    # Validation
    # =====================================================

    def validate_history(self):
        """
        Validate training history.
        """

        if not self.history:
            raise ValueError(
                "Training history is empty."
            )

        required = [
            "train_loss",
            "val_loss"
        ]

        for key in required:

            if key not in self.history:
                raise ValueError(
                    f"Missing history key : {key}"
                )

        train_loss = self.history["train_loss"]
        val_loss = self.history["val_loss"]

        if len(train_loss) != len(val_loss):
            raise ValueError(
                "train_loss and val_loss have different lengths."
            )

        if len(train_loss) == 0:
            raise ValueError(
                "History contains zero epochs."
            )

    def validate_metrics(self):
        """
        Validate metrics dictionary.
        """

        if not self.metrics:
            raise ValueError(
                "Metrics dictionary is empty."
            )

        required_metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "mae",
            "sensitivity",
            "specificity",
            "score_error"
        ]

        for task, values in self.metrics.items():

            for metric in required_metrics:

                if metric not in values:
                    raise ValueError(
                        f"{task} missing metric '{metric}'"
                    )

    def validate_predictions(self):
        """
        Validate prediction dictionaries.
        """

        if not self.predictions:

            raise ValueError(
                "Predictions are empty."
            )

        if not self.targets:

            raise ValueError(
                "Targets are empty."
            )

        for task in self.predictions:

            if task not in self.targets:
                raise ValueError(
                    f"Target missing for task '{task}'"
                )

            if len(self.predictions[task]) != len(self.targets[task]):
                raise ValueError(
                    f"Prediction length mismatch for task '{task}'"
                )

    def validate_probabilities(self):
        """
        Validate probability outputs.
        """

        if not self.probabilities:

            raise ValueError(
                "Probabilities are empty."
            )

        for task, probs in self.probabilities.items():

            probs = np.asarray(probs)

            if probs.ndim != 2:
                raise ValueError(
                    f"{task} probabilities must be NxC"
                )

    def validate(self):
        """
        Validate the complete experiment.
        """

        self.validate_history()
        self.validate_metrics()
        self.validate_predictions()

        if self.probabilities:
            self.validate_probabilities()

    # =====================================================
    # History
    # =====================================================

    def best_validation_loss(self) -> float:
        """
        Lowest validation loss.
        """

        self.validate_history()

        return min(
            self.history["val_loss"]
        )

    def best_epoch(self) -> int:
        """
        Epoch with minimum validation loss.
        """

        self.validate_history()
        losses = self.history["val_loss"]

        return losses.index(
            min(losses)
        ) + 1

    def last_epoch(self) -> int:
        """
        Last completed epoch.
        """

        self.validate_history()

        return len(
            self.history["train_loss"]
        )

    def total_epochs(self) -> int:
        """
        Alias for last_epoch().
        """

        return self.last_epoch()

    # =====================================================
    # History DataFrame
    # =====================================================

    def history_dataframe(self):
        """
        Returns
        -------
        pandas.DataFrame
        """

        self.validate_history()

        data = {

            "Epoch":
                range(
                    1,
                    len(
                        self.history["train_loss"]
                    ) + 1
                ),

            "Train Loss":
                self.history["train_loss"],

            "Validation Loss":
                self.history["val_loss"]
        }

        if self.learning_rates:
            data["Learning Rate"] = self.learning_rates

        return pd.DataFrame(data)
    
    # =====================================================
    # Generic Metric Utilities
    # =====================================================

    def mean_metric(
        self,
        metric_name: str
    ) -> float:
        """
        Compute mean value of a metric across all tasks.

        Parameters
        ----------
        metric_name : str

        Returns
        -------
        float
        """

        self.validate_metrics()
        values = []

        for task_metrics in self.metrics.values():
            values.append(
                task_metrics[metric_name]
            )

        return float(np.mean(values))


    def mean_accuracy(self):
        return self.mean_metric("accuracy")

    def mean_precision(self):
        return self.mean_metric("precision")

    def mean_recall(self):
        return self.mean_metric("recall")

    def mean_f1(self):
        return self.mean_metric("f1")

    def mean_mae(self):
        return self.mean_metric("mae")

    def mean_sensitivity(self):
        return self.mean_metric("sensitivity")

    def mean_specificity(self):
        return self.mean_metric("specificity")


    # =====================================================
    # Task Ranking
    # =====================================================

    def task_by_metric(
        self,
        metric="accuracy",
        mode="max"
    ):
        """
        Returns best/worst task according
        to the requested metric.
        """

        self.validate_metrics()

        if mode not in ["max", "min"]:
            raise ValueError(
                "mode must be 'max' or 'min'."
            )

        fn = max if mode == "max" else min

        return fn(
            self.metrics,
            key=lambda task:
            self.metrics[task][metric]
        )


    def best_task(
        self,
        metric="accuracy"
    ):
        
        return self.task_by_metric(
            metric,
            mode="max"
        )


    def worst_task(
        self,
        metric="accuracy"
    ):

        return self.task_by_metric(
            metric,
            mode="min"
        )


    # =====================================================
    # Metrics DataFrame
    # =====================================================

    def metrics_dataframe(self):
        """
        Convert metrics dictionary into
        pandas DataFrame.
        """

        self.validate_metrics()
        rows = []

        for task, values in self.metrics.items():
            row = {
                "Task": task
            }

            row.update(values)
            rows.append(row)

        df = pd.DataFrame(rows)

        return df


    # =====================================================
    # Prediction DataFrame
    # =====================================================

    def predictions_dataframe(self):
        """
        Returns predictions DataFrame.
        """

        self.validate_predictions()
        rows = []

        for task in self.predictions:
            preds = self.predictions[task]
            gts = self.targets[task]

            for idx in range(len(preds)):
                row = {
                    "Task": task,
                    "Prediction": int(preds[idx]),
                    "Ground Truth": int(gts[idx])
                }

                if len(self.case_ids):
                    row["Case ID"] = self.case_ids[idx]

                rows.append(row)

        return pd.DataFrame(rows)


    # =====================================================
    # Confidence DataFrame
    # =====================================================

    def confidence_dataframe(self):
        """
        Convert prediction confidence
        into DataFrame.
        """

        self.validate_predictions()
        self.validate_probabilities()

        rows = []

        for task in self.probabilities:
            probs = np.asarray(
                self.probabilities[task]
            )

            preds = self.predictions[task]
            gts = self.targets[task]

            for idx in range(len(probs)):
                confidence = float(
                    np.max(probs[idx])
                )

                prediction = int(preds[idx])
                target = int(gts[idx])

                row = {
                    "Task": task,
                    "Confidence": confidence,
                    "Prediction": prediction,
                    "Ground Truth": target,
                    "Correct":
                        prediction == target
                }

                if len(self.case_ids):
                    row["Case ID"] = self.case_ids[idx]

                rows.append(row)

        return pd.DataFrame(rows)


    # =====================================================
    # Score Error DataFrame
    # =====================================================

    def score_error_dataframe(self):
        """
        Convert score error metrics
        into DataFrame.
        """

        self.validate_metrics()
        rows = []

        for task, values in self.metrics.items():

            error = values["score_error"]

            rows.append({
                "Task": task,
                "Exact": error["exact"],
                "Off By One": error["off_by_one"],
                "Off By Two": error["off_by_two"]
            })

        return pd.DataFrame(rows)
    
    # =====================================================
    # Experiment Status
    # =====================================================

    def status(self):
        """
        Returns experiment status.

        Returns
        -------
        str
        """

        if not self.history:
            return "MISSING_HISTORY"

        if not self.metrics:
            return "MISSING_METRICS"

        if not self.predictions:
            return "MISSING_PREDICTIONS"

        if not self.targets:
            return "MISSING_TARGETS"

        try:
            self.validate()

        except Exception:
            return "INVALID"

        return "COMPLETE"

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):
        """
        Returns experiment summary as string.
        """

        lines = []

        lines.append("=" * 70)
        lines.append("Experiment Summary")
        lines.append("=" * 70)

        # -------------------------------------------------

        lines.append(
            f"Experiment Name : {self.metadata.experiment_name}"
        )

        lines.append(
            f"Backbone        : {self.metadata.backbone}"
        )

        lines.append(
            f"Optimizer       : {self.metadata.optimizer}"
        )

        lines.append(
            f"Scheduler       : {self.metadata.scheduler}"
        )

        lines.append(
            f"Status          : {self.status()}"
        )

        lines.append("-" * 70)

        # -------------------------------------------------

        if self.history:

            lines.append(
                f"Epochs Trained  : {self.total_epochs()}"
            )

            lines.append(
                f"Best Epoch      : {self.best_epoch()}"
            )

            lines.append(
                f"Best Val Loss   : {self.best_validation_loss():.4f}"
            )

            lines.append("-" * 70)

        # -------------------------------------------------

        if self.metrics:

            lines.append(
                f"Mean Accuracy   : {self.mean_accuracy():.4f}"
            )

            lines.append(
                f"Mean Precision  : {self.mean_precision():.4f}"
            )

            lines.append(
                f"Mean Recall     : {self.mean_recall():.4f}"
            )

            lines.append(
                f"Mean F1         : {self.mean_f1():.4f}"
            )

            lines.append(
                f"Mean MAE        : {self.mean_mae():.4f}"
            )

            lines.append(
                f"Mean Sensitivity: {self.mean_sensitivity():.4f}"
            )

            lines.append(
                f"Mean Specificity: {self.mean_specificity():.4f}"
            )

            lines.append("-" * 70)

            lines.append(
                f"Best Task       : {self.best_task()}"
            )

            lines.append(
                f"Worst Task      : {self.worst_task()}"
            )

            lines.append("-" * 70)

        # -------------------------------------------------

        if self.case_ids:

            lines.append(
                f"Patients        : {self.num_cases()}"
            )

        lines.append(
            f"Clinical Tasks  : {self.num_tasks()}"
        )

        lines.append("=" * 70)

        return "\n".join(lines)

    # =====================================================
    # Dictionary Representation
    # =====================================================

    def to_dict(self):
        """
        Convert experiment into dictionary.
        """

        return {
            "metadata": self.metadata,
            "history": self.history,
            "metrics": self.metrics,
            "confusion_matrices": self.confusion_matrices,
            "predictions": self.predictions,
            "targets": self.targets,
            "probabilities": self.probabilities,
            "case_ids": self.case_ids,
            "learning_rates": self.learning_rates,
            "losses": self.losses
        }

    # =====================================================
    # Length
    # =====================================================

    def __len__(self):
        """
        Number of patients.
        """

        return self.num_cases()

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):
        return self.summary()

    # =====================================================
    # Representation
    # =====================================================

    def __repr__(self):

        return (
            f"ExperimentResult("
            f"experiment='{self.metadata.experiment_name}', "
            f"status='{self.status()}', "
            f"patients={self.num_cases()}, "
            f"tasks={self.num_tasks()})"
        )
    
