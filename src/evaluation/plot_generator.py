"""
==========================================================
Plot Generator

Generates every figure for an experiment.

==========================================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import ConfusionMatrixDisplay

from src.evaluation.evaluation_module import (
    EvaluationModule
)

from src.evaluation.experiment_result import (
    ExperimentResult
)

import src.configs.baseline_config as config


class PlotGenerator(EvaluationModule):

    """
    Generates publication-quality figures
    from ExperimentResult.
    """

    # =====================================================
    # Constructor
    # =====================================================

    def __init__(
        self,
        config
    ):

        super().__init__(config)

        self.root_plot_dir = (
            Path(config.EXPERIMENT_DIR)
            / "plots"
        )

        self.training_dir = (
            self.root_plot_dir
            / "training"
        )

        self.metric_dir = (
            self.root_plot_dir
            / "metrics"
        )

        self.confusion_dir = (
            self.root_plot_dir
            / "confusion"
        )

        self.confidence_dir = (
            self.root_plot_dir
            / "confidence"
        )

        self.dashboard_dir = (
            self.root_plot_dir
            / "dashboard"
        )

        directories = [
            self.root_plot_dir,
            self.training_dir,
            self.metric_dir,
            self.confusion_dir,
            self.confidence_dir,
            self.dashboard_dir
        ]

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

        plt.style.use("default")

        self.log(
            "PlotGenerator initialized."
        )

    # =====================================================
    # Validation
    # =====================================================

    def _validate_result(
        self,
        result
    ):

        if not isinstance(result, ExperimentResult):
            raise TypeError(
                "Expected ExperimentResult."
            )

        status = result.status()

        if status != "COMPLETE":
            raise ValueError(
                f"ExperimentResult is {status}."
            )

    # =====================================================
    # Figure
    # =====================================================

    def _new_figure(
        self
    ):

        plt.figure(
            figsize=self.figure_size
        )

    # =====================================================
    # Save Plot
    # =====================================================

    def _save_plot(
        self,
        folder,
        filename,
        close=True
    ):

        save_path = folder / filename

        plt.tight_layout()

        if self.save_figures:
            plt.savefig(
                save_path,
                dpi=self.figure_dpi,
                bbox_inches="tight"
            )

        if self.show_figures:
            plt.show()

        if close:
            plt.close()

        self.log(
            f"Saved {save_path.name}"
        )

    # =====================================================
    # Generic Bar Plot
    # =====================================================

    def _bar_plot(
        self,
        labels,
        values,
        title,
        ylabel,
        folder,
        filename,
        ylim=None,
        annotate=True
    ):

        self._new_figure()

        bars = plt.bar(
            labels,
            values
        )

        if ylim is not None:
            plt.ylim(
                *ylim
            )

        plt.title(title)
        plt.ylabel(ylabel)

        plt.xticks(
            rotation=25
        )

        if annotate:

            for bar in bars:

                height = bar.get_height()

                plt.text(
                    bar.get_x()
                    + bar.get_width()/2,
                    height,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9
                )

        fig = plt.gcf()
        self._save_plot(
            folder,
            filename
        )
        return fig

    # =====================================================
    # Extract Metric
    # =====================================================

    def _extract_metric(
        self,
        result,
        metric_name
    ):

        labels = []
        values = []

        metrics = result.metrics

        for task in self.tasks:

            labels.append(
                task.replace(
                    "_",
                    " "
                ).title()
            )

            values.append(
                metrics[task][metric_name]
            )

        return labels, values
    
    # =====================================================
    # Loss Curve
    # =====================================================

    def plot_loss(
        self,
        result: ExperimentResult
    ):
        """
        Plot training and validation loss.
        """

        self._validate_result(result)
        history = result.history
        self._new_figure()

        epochs = range(
            1,
            len(history["train_loss"]) + 1
        )

        plt.plot(
            epochs,
            history["train_loss"],
            linewidth=2,
            label="Train"
        )

        plt.plot(
            epochs,
            history["val_loss"],
            linewidth=2,
            label="Validation"
        )

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training History")
        plt.grid(alpha=0.30)
        plt.legend()

        fig = plt.gcf()
        self._save_plot(
            self.training_dir,
            f"loss_curve.{config.PLOT_FORMAT}"
        )
        return fig

    # =====================================================
    # Learning Rate Curve
    # =====================================================

    def plot_learning_rate(
        self,
        result: ExperimentResult
    ):
        """
        Plot learning rate schedule.
        """

        self._validate_result(result)

        if len(result.learning_rates) == 0:

            self.log(
                "Learning rate history unavailable."
            )

            return

        self._new_figure()

        epochs = range(
            1,
            len(result.learning_rates) + 1
        )

        plt.plot(
            epochs,
            result.learning_rates,
            linewidth=2
        )

        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.grid(alpha=0.30)

        fig = plt.gcf()
        self._save_plot(
            self.training_dir,
            "learning_rate.png"
        )
        return fig

    # =====================================================
    # Single Metric Plot
    # =====================================================

    def plot_metric(
        self,
        result: ExperimentResult,
        metric_name,
        title=None,
        filename=None,
        ylim=(0, 1)
    ):
        """
        Plot one evaluation metric.
        """

        self._validate_result(result)

        labels, values = self._extract_metric(
            result,
            metric_name
        )

        if title is None:

            title = metric_name.replace(
                "_",
                " "
            ).title()

        if filename is None:

            filename = f"{metric_name}.png"

        return self._bar_plot(
            labels=labels,
            values=values,
            title=title,
            ylabel=metric_name.replace(
                "_",
                " "
            ).title(),
            folder=self.metric_dir,
            filename=filename,
            ylim=ylim
        )

    # =====================================================
    # Plot All Metrics
    # =====================================================

    def plot_all_metrics(
        self,
        result: ExperimentResult
    ):
        """
        Plot every evaluation metric.
        """

        metric_list = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "mae",
            "sensitivity",
            "specificity"
        ]

        for metric in metric_list:

            if metric == "mae":
                ylim = None

            else:
                ylim = (0, 1)

            self.plot_metric(  
                result,
                metric_name=metric,
                ylim=ylim
            )

    # =====================================================
    # Score Error Plot
    # =====================================================

    def plot_score_error(
        self,
        result: ExperimentResult
    ):
        """
        Plot Exact / Off-by-One / Off-by-Two
        distribution.
        """

        self._validate_result(result)
        df = result.score_error_dataframe()
        labels = df["Task"]
        exact = df["Exact"]
        off1 = df["Off By One"]
        off2 = df["Off By Two"]

        x = np.arange(len(labels))
        width = 0.25
        self._new_figure()

        plt.bar(
            x - width,
            exact,
            width,
            label="Exact"
        )

        plt.bar(
            x,
            off1,
            width,
            label="±1"
        )

        plt.bar(
            x + width,
            off2,
            width,
            label="±2"
        )

        plt.xticks(
            x,
            labels,
            rotation=25
        )

        plt.ylim(0, 1)
        plt.ylabel("Percentage")
        plt.title("Prediction Error Distribution")

        plt.grid(
            axis="y",
            alpha=0.30
        )

        plt.legend()

        fig = plt.gcf()
        self._save_plot(
            self.metric_dir,
            "score_error.png"
        )
        return fig

    # =====================================================
    # Metric Comparison Plot
    # =====================================================

    def plot_metric_comparison(
        self,
        result: ExperimentResult
    ):
        """
        Compare all metrics together.
        """

        self._validate_result(result)
        df = result.metrics_dataframe()

        if "score_error" in df.columns:
            # Safely extract and expand out the keys if a nested column dictionary style exists
            error_cols = df["score_error"].apply(lambda d: d if isinstance(d, dict) else {})
            df["Exact"] = error_cols.apply(lambda d: d.get("exact", np.nan))
            df["Off By One"] = error_cols.apply(lambda d: d.get("off_by_one", np.nan))
            df["Off By Two"] = error_cols.apply(lambda d: d.get("off_by_two", np.nan))
            df = df.drop(columns=["score_error"])

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "sensitivity",
            "specificity"
        ]

        x = np.arange(len(df))
        width = 0.12
        self._new_figure()

        for idx, metric in enumerate(metric_names):

            plt.bar(
                x + idx * width,
                df[metric],
                width,
                label=metric.upper()
            )

        plt.xticks(
            x + width * 2.5,
            df["Task"],
            rotation=25
        )

        plt.ylim(0, 1)
        plt.ylabel("Score")
        plt.title("Clinical Metric Comparison")

        plt.legend(
            fontsize=8
        )

        fig = plt.gcf()
        self._save_plot(
            self.metric_dir,
            "metric_comparison.png"
        )
        return fig

    # =====================================================
    # Single Confusion Matrix
    # =====================================================

    def plot_confusion_matrix(
        self,
        result: ExperimentResult,
        task: str
    ):
        """
        Plot confusion matrix for a single task.
        """

        self._validate_result(result)

        if task not in result.confusion_matrices:
            raise ValueError(
                f"Confusion matrix missing for {task}"
            )

        cm = result.confusion_matrices[task]
        self._new_figure()

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=self.class_names[task]
        )

        disp.plot(
            cmap="Blues",
            colorbar=False
        )

        plt.title(
            task.replace(
                "_",
                " "
            ).title()
        )

        fig = plt.gcf()
        self._save_plot(
            self.confusion_dir,
            f"{task}.png"
        )
        return fig

    # =====================================================
    # All Confusion Matrices
    # =====================================================

    def plot_all_confusion_matrices(
        self,
        result: ExperimentResult
    ):
        """
        Generate confusion matrices for all tasks.
        """

        self._validate_result(result)

        for task in self.tasks:
            self.plot_confusion_matrix(
                result,
                task
            )

    # =====================================================
    # Confidence Histogram
    # =====================================================

    def plot_confidence_distribution(
        self,
        result: ExperimentResult
    ):
        """
        Distribution of prediction confidence.
        """

        self._validate_result(result)

        df = result.confidence_dataframe()

        self._new_figure()

        plt.hist(
            df["Confidence"],
            bins=20,
            edgecolor="black"
        )

        plt.xlabel("Confidence")
        plt.ylabel("Frequency")
        plt.title("Prediction Confidence")
        plt.grid(alpha=0.30)

        fig = plt.gcf()
        self._save_plot(
            self.confidence_dir,
            "confidence_distribution.png"
        )
        return fig

    # =====================================================
    # Correct vs Incorrect Confidence
    # =====================================================

    def plot_correct_vs_incorrect(
        self,
        result: ExperimentResult
    ):
        """
        Compare confidence for
        correct vs incorrect predictions.
        """

        self._validate_result(result)

        df = result.confidence_dataframe()

        correct = df[
            df["Correct"] == True
        ]

        incorrect = df[
            df["Correct"] == False
        ]

        self._new_figure()

        plt.hist(
            correct["Confidence"],
            alpha=0.6,
            bins=20,
            label="Correct"
        )

        plt.hist(
            incorrect["Confidence"],
            alpha=0.6,
            bins=20,
            label="Incorrect"
        )

        plt.legend()
        plt.xlabel("Confidence")
        plt.ylabel("Frequency")
        plt.title("Confidence Distribution")
        plt.grid(alpha=0.30)

        fig = plt.gcf()
        self._save_plot(
            self.confidence_dir,
            "correct_vs_incorrect.png"
        )
        return fig

    # =====================================================
    # Summary Dashboard
    # =====================================================

    def plot_summary_dashboard(
        self,
        result: ExperimentResult
    ):
        """
        Generates experiment summary figure.
        """

        self._validate_result(result)

        # Updated to pull dimensions dynamically from config via self.figure_size
        fig = plt.figure(
            figsize=self.figure_size
        )

        plt.axis("off")

        text = result.summary()

        plt.text(
            0.02,
            0.98,
            text,
            fontsize=11,
            va="top",
            family="monospace"
        )

        self._save_plot(
            self.dashboard_dir,
            "summary_dashboard.png",
            close=False
        )

        plt.close(fig)

    # =====================================================
    # Generate Everything
    # =====================================================

    def generate_all(
        self,
        result: ExperimentResult
    ):
        """
        Generates every available figure.
        """

        self._validate_result(result)

        self.log(
            "Generating experiment plots..."
        )

        # ------------------------
        # Training
        # ------------------------

        try:
            self.plot_loss(result)
        except Exception as e:
            self.log(f"Loss plot failed: {e}")

        try:
            self.plot_learning_rate(result)
        except Exception as e:
            self.log(f"Learning rate plot failed: {e}")

        # ------------------------
        # Metrics
        # ------------------------

        try:
            self.plot_all_metrics(result)
        except Exception as e:
            self.log(f"All metrics plotting failed: {e}")

        try:
            self.plot_metric_comparison(result)
        except Exception as e:
            self.log(f"Metric comparison plot failed: {e}")

        try:
            self.plot_score_error(result)
        except Exception as e:
            self.log(f"Score error plot failed: {e}")

        # ------------------------
        # Confusion
        # ------------------------

        try:
            self.plot_all_confusion_matrices(result)
        except Exception as e:
            self.log(f"Confusion matrices plotting failed: {e}")

        # ------------------------
        # Confidence
        # ------------------------

        if result.probabilities:
            try:
                self.plot_confidence_distribution(result)
            except Exception as e:
                self.log(f"Confidence distribution plot failed: {e}")
                
            try:
                self.plot_correct_vs_incorrect(result)
            except Exception as e:
                self.log(f"Correct vs incorrect plot failed: {e}")

        # ------------------------
        # Dashboard
        # ------------------------

        try:
            self.plot_summary_dashboard(result)
        except Exception as e:
            self.log(f"Summary dashboard plot failed: {e}")

        self.log(
            "All plots generated successfully."
        )