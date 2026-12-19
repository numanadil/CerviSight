import torch
import torch.nn as nn


class SharedProjection(nn.Module):

    """
    Clinical Meaning
    ----------------
    Integrates paired-image information into a unified
    patient representation before clinical reasoning.

    Machine Learning Meaning
    ------------------------
    Learns a compact latent representation for
    multi-task prediction.

    Input
    -----
    [Batch, 3584]

    Output
    ------
    [Batch, 1024]
    """

    # Constructor
    def __init__(
        self,
        input_dim=3584,
        hidden_dim=1024,
        dropout=0.3
    ):

        super().__init__()

        # Single Projection Block
        self.projection = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.BatchNorm1d(hidden_dim),

            nn.ReLU(inplace=True),

            nn.Dropout(dropout)

        )

    # Forward pass
    def forward(self, x):

        return self.projection(x)