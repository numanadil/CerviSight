"""
Base Trainer

Responsible for orchestrating the complete training pipeline.

Responsibilities
----------------
- Device management
- Forward pass
- Loss computation
- Training loop
- Validation loop
- Checkpointing
- Prediction export
- Metric logging

The trainer contains NO model-specific logic.
"""

from pathlib import Path
import torch

import numpy as np
from src.evaluation.metrics import compute_all_metrics

from src.evaluation.experiment_metadata import ExperimentMetadata
from src.evaluation.experiment_result import ExperimentResult

import json
import pandas as pd

from src.utils.average_meter import AverageMeter

from tqdm import tqdm

class BaseTrainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        early_stopping,
        device,
        config
    ):
        
        # Internal Variables 
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.device = device
        self.config = config

        # ---------------------------------------------------
        # Experiment Result Storage
        # ---------------------------------------------------

        self.experiment_result = None

        # ---------------------------------------------------
        # Training History
        # ---------------------------------------------------

        self.history = []

        # ---------------------------------------------------
        # Best Validation Loss
        # ---------------------------------------------------

        self.best_val_loss = float("inf")

        # ---------------------------------------------------
        # Create Experiment Directories
        # ---------------------------------------------------

        Path(config.CHECKPOINT_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

        Path(config.PREDICTION_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

        Path(config.METRIC_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

        Path(config.LOG_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

    # =======================================================
    # Move Batch To Device
    # =======================================================

        # Later, if we add ROI masks or SCJ masks, we modify only this function.
    def _move_to_device(self, batch):

        batch["pre_image"] = batch["pre_image"].to(self.device)
        batch["post_image"] = batch["post_image"].to(self.device)

        for key in batch["targets"]:
            batch["targets"][key] = (
                batch["targets"][key].to(self.device)
            )

        return batch
        
    # =======================================================
    # Forward Pass
    # =======================================================

    def _forward(self, batch):

        return self.model(
            batch["pre_image"],
            batch["post_image"]
        )
    
    # =======================================================
    # Compute Loss
    # =======================================================

    def _compute_loss(
        self,
        predictions,
        targets
    ):
        
        return self.criterion(
            predictions,
            targets
        )
    
    #Later we'll add AMP here.
    """def _backward(
        self,
        loss
    ):
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()"""
    
    # =======================================================
    # Training
    # =======================================================

    def train_epoch(self):

        """
        Train model for one epoch.

        Returns
        -------
        dict
            {
                "loss": float,
            }
        """

        self.model.train()
        loss_meter = AverageMeter()
        #num_batches = len(self.train_loader)

        """all_predictions = {
            "acetowhite": [],
            "lesion_margin": [],
            "lesion_size": [],
            "scj": [],
            "surface_lesion": [],
            "contact_bleeding": []
        }

        all_targets = {
            "acetowhite": [],
            "lesion_margin": [],
            "lesion_size": [],
            "scj": [],
            "surface_lesion": [],
            "contact_bleeding": []
        }"""

        for batch in tqdm(
            self.train_loader,
            desc="Training",
            leave=False
        ):

            batch = self._move_to_device(batch)
            predictions = self._forward(batch)

            losses = self._compute_loss(
                predictions,
                batch["targets"]
            )

            total_loss = losses["total"]
            self.optimizer.zero_grad()
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.GRADIENT_CLIP
            )

            self.optimizer.step()

            loss_meter.update(
                total_loss.item(),
                batch["pre_image"].size(0)
            )

            # Store predictions and targets
            """for task in all_predictions.keys():
                pred = torch.argmax(
                    predictions[task],
                    dim=1
                )

                all_predictions[task].append(
                    pred.detach().cpu()
                )

                all_targets[task].append(
                    batch["targets"][task]
                    .detach()
                    .cpu()
                )

        # Concatenate tensors
        for task in all_predictions.keys():

            all_predictions[task] = torch.cat(
                all_predictions[task]
            )

            all_targets[task] = torch.cat(
                all_targets[task]
            )"""

        epoch_loss = loss_meter.avg

        return {
            "loss": epoch_loss
        }
    
    # =======================================================
    # Validation
    # =======================================================

    def validate_epoch(self):
        """
        Validate model for one epoch.

        Returns
        -------
        dict
        {
            "loss": float,
            "metrics": dict,
            "confusion_matrices": dict,
            "predictions": dict,
            "targets": dict,
            "probabilities": dict,
            "case_ids": list
        }
        """

        self.model.eval()

        loss_meter = AverageMeter()

        tasks = self.config.TASKS

        all_predictions = {task: [] for task in tasks}
        all_targets = {task: [] for task in tasks}
        all_probabilities = {task: [] for task in tasks}

        case_ids = []

        with torch.no_grad():

            for batch in tqdm(
                self.val_loader,
                desc="Validation",
                leave=False
            ):
                batch = self._move_to_device(batch)
                outputs = self._forward(batch)

                losses = self._compute_loss(
                    outputs,
                    batch["targets"]
                )

                # Extract "total" key from loss dictionary just like train_epoch
                loss_meter.update(
                    losses["total"].item(),
                    batch["pre_image"].size(0)
                )

                # Save case IDs
                case_ids.extend(batch["case_id"])

                # Process each clinical task
                for task in tasks:

                    probs = torch.softmax(
                        outputs[task],
                        dim=1
                    )

                    preds = torch.argmax(
                        probs,
                        dim=1
                    )

                    all_predictions[task].append(
                        preds.cpu()
                    )

                    all_targets[task].append(
                        batch["targets"][task].cpu()
                    )

                    all_probabilities[task].append(
                        probs.cpu()
                    )

        # -----------------------------------------------------
        # Concatenate batches
        # -----------------------------------------------------

        for task in tasks:

            all_predictions[task] = torch.cat(
                all_predictions[task]
            )

            all_targets[task] = torch.cat(
                all_targets[task]
            )

            all_probabilities[task] = (
                torch.cat(all_probabilities[task])
                .numpy()
            )

        # -----------------------------------------------------
        # Convert to numpy
        # -----------------------------------------------------

        prediction_numpy = {
            task: all_predictions[task].numpy()
            for task in tasks
        }

        target_numpy = {
            task: all_targets[task].numpy()
            for task in tasks
        }

        # -----------------------------------------------------
        # Compute metrics
        # -----------------------------------------------------

        metrics, confusion_matrices = compute_all_metrics(
            prediction_numpy,
            target_numpy
        )

        epoch_loss = loss_meter.avg

        return {
            "loss": epoch_loss,
            "metrics": metrics,
            "confusion_matrices": confusion_matrices,
            "predictions": all_predictions,
            "targets": all_targets,
            "probabilities": all_probabilities,
            "case_ids": case_ids
        }
    
    # -----------------------------------------------------
    # Save Checkpoints
    # -----------------------------------------------------
    
    def save_checkpoint(self, epoch, val_loss):
        """
        Save latest checkpoint and best checkpoint.
        """
        # Determine if this is the best model and update the baseline first
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_val_loss = val_loss

        # Build the checkpoint dictionary with the updated best_val_loss value
        checkpoint = {

            "epoch": epoch,

            "model_state_dict":
                self.model.state_dict(),

            "optimizer_state_dict":
                self.optimizer.state_dict(),

            "scheduler_state_dict":
                self.scheduler.state_dict(),

            "best_val_loss":
                self.best_val_loss,

            "val_loss":
                val_loss,

            "history":
                self.history
        }

        # Make sure the directory exists
        checkpoint_dir = Path(self.config.CHECKPOINT_DIR)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save the latest 
        latest_path = checkpoint_dir / "latest_model.pt"
        torch.save(
            checkpoint,
            latest_path
        )

        # Save the best 
        if is_best:
            best_path = checkpoint_dir / "best_model.pt"

            torch.save(
                checkpoint,
                best_path
            )
            
    # -----------------------------------------------------
    # Load Checkpoints
    # -----------------------------------------------------

    def load_checkpoint(self, checkpoint_path):
        """
        Resume training from checkpoint.
        """

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        self.best_val_loss = checkpoint["best_val_loss"]

        self.history = checkpoint["history"]

        return checkpoint["epoch"]
    
    # -----------------------------------------------------
    # Convert NumPy Types to Python types
    # -----------------------------------------------------
    
    def _convert_to_python(self, obj):

        if isinstance(obj, dict):
            return {
                k: self._convert_to_python(v)
                for k, v in obj.items()
            }

        elif isinstance(obj, list):
            return [
                self._convert_to_python(v)
                for v in obj
            ]

        elif hasattr(obj, "item"):
            return obj.item()

        else:
            return obj
        
    # -----------------------------------------------------
    # Save Metrics in Json
    # -----------------------------------------------------
    
    def save_metrics(
        self,
        epoch,
        metrics
        ):
        """
        Save validation metrics as JSON.
        """

        file_path = (
            Path(self.config.METRIC_DIR)
            / f"epoch_{epoch:03d}.json"
        )

        with open(file_path, "w") as f:
            metrics = self._convert_to_python(metrics)
            json.dump(
                metrics,
                f,
                indent=4
            )

    # -----------------------------------------------------
    # Export Predictions
    # -----------------------------------------------------

    def export_predictions(
        self,
        epoch,
        results
    ):
        """
        Save predictions for error analysis.
        """

        rows = []

        tasks = self.config.TASKS

        num_cases = len(results["case_ids"])

        for i in range(num_cases):
            
            case_id = results["case_ids"][i]

            if torch.is_tensor(case_id):
                case_id = int(case_id.item())

            row = {
                "case_id": case_id
            }

            for task in tasks:

                pred = int(
                    results["predictions"][task][i]
                )

                gt = int(
                    results["targets"][task][i]
                )

                prob = results["probabilities"][task][i]

                confidence = float(
                    prob.max()
                )

                row[f"{task}_pred"] = pred
                row[f"{task}_gt"] = gt
                row[f"{task}_confidence"] = confidence
                row[f"{task}_correct"] = (
                    pred == gt
                )

            rows.append(row)

        df = pd.DataFrame(rows)

        file_path = (
            Path(self.config.PREDICTION_DIR)
            / f"epoch_{epoch:03d}.csv"
        )

        file_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(
            file_path,
            index=False
        )

    # -----------------------------------------------------
    # Helper Functions for ExperimentResult Construction
    # -----------------------------------------------------

    def _build_history(self):
        """
        Convert trainer history into ExperimentResult format.
        """

        history = {
            "train_loss": [],
            "val_loss": []
        }

        learning_rates = []

        for epoch in self.history:

            history["train_loss"].append(
                epoch["train_loss"]
            )

            history["val_loss"].append(
                epoch["val_loss"]
            )

            learning_rates.append(
                epoch["learning_rate"]
            )

        return history, learning_rates

    def _build_metadata(self):
        """
        Build ExperimentMetadata from configuration.
        """
        import datetime

        return ExperimentMetadata(
            experiment_name=self.config.EXPERIMENT_NAME,
            experiment_dir=Path(self.config.EXPERIMENT_DIR),
            backbone=self.config.BACKBONE,
            optimizer=self.config.OPTIMIZER,
            scheduler=self.config.SCHEDULER,
            image_size=self.config.IMAGE_SIZE,
            batch_size=self.config.BATCH_SIZE,
            epochs=self.config.EPOCHS,
            seed=self.config.SEED,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            pytorch_version=torch.__version__,
            cuda_version=torch.version.cuda if (torch.cuda.is_available() and torch.version.cuda) else "None",
            date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

    def _build_experiment_result(
        self,
        val_results
    ):
        """
        Build ExperimentResult from the final validation epoch.
        """

        history, learning_rates = (
            self._build_history()
        )

        result = ExperimentResult(

            metadata=self._build_metadata()

        )

        result.history = history
        result.learning_rates = learning_rates

        result.metrics = (
            val_results["metrics"]
        )

        result.confusion_matrices = (
            val_results["confusion_matrices"]
        )

        # Ensure dictionary values are NumPy arrays (safe check for tensors or array instances)
        result.predictions = {
            k: (v.numpy() if hasattr(v, "numpy") else v)
            for k, v in
            val_results["predictions"].items()
        }

        result.targets = {
            k: (v.numpy() if hasattr(v, "numpy") else v)
            for k, v in
            val_results["targets"].items()
        }

        result.probabilities = (
            val_results["probabilities"]
        )

        result.case_ids = (
            val_results["case_ids"]
        )

        result.losses = {

            "train": history["train_loss"],

            "validation": history["val_loss"]

        }

        return result

    # -----------------------------------------------------
    # Fit Function
    # -----------------------------------------------------

    def fit(self):

        val_results = None

        for epoch in range(
            self.config.EPOCHS
        ):

            train_results = (
                self.train_epoch()
            )

            val_results = (
                self.validate_epoch()
            )

            train_loss = (
                train_results["loss"]
            )

            val_loss = (
                val_results["loss"]
            )

            self.scheduler.step(
                val_loss
            )

            self.history.append({
                "epoch":
                    epoch + 1,

                "learning_rate":
                    self.optimizer
                    .param_groups[0]["lr"],

                "train_loss":
                    train_loss,

                "val_loss":
                    val_loss,

                "metrics":
                    val_results["metrics"]
            })

            self.save_metrics(
                epoch + 1,
                val_results["metrics"]
            )

            self.export_predictions(
                epoch + 1,
                val_results
            )

            self.save_checkpoint(
                epoch + 1,
                val_loss
            )

            print(
                f"Epoch "
                f"{epoch+1}/"
                f"{self.config.EPOCHS}"
            )

            print(
                f"Train Loss : "
                f"{train_loss:.4f}"
            )

            print(
                f"Validation Loss : "
                f"{val_loss:.4f}"
            )

            print("-"*50)
            stop = self.early_stopping(
                val_loss
            )

            if stop:
                print(
                    "Early stopping triggered."
                )
                break

        result = self._build_experiment_result(
            val_results
        )

        self.experiment_result = result

        return result