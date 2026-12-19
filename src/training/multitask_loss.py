import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):

    """
    Baseline Multi-task Loss

    Computes CrossEntropy loss for all
    six clinical observation modules.
    """

    def __init__(self):

        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, predictions, targets):

        losses = {}
        total_loss = 0

        for task_name, logits in predictions.items():
            loss = self.criterion(
                logits,
                targets[task_name]
            )

            losses[task_name] = loss
            total_loss += loss

        losses["total"] = total_loss

        return losses