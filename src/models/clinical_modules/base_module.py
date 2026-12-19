import torch.nn as nn


class BaseClinicalModule(nn.Module):
    """
    Base Clinical Observation Module

    Clinical Meaning
    ----------------
    Predicts one clinical observation from the
    shared patient representation.

    Machine Learning Meaning
    ------------------------
    Standard multi-class prediction block.

    Input
    -----
    [Batch,1024]

    Output
    ------
    [Batch,3]
    """

    def __init__(
        self,
        input_dim=1024,
        hidden_dim=256,
        num_classes=3,
        dropout=0.3
    ):

        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.ReLU(inplace=True),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim, num_classes)

        )

    def forward(self, x):

        return self.classifier(x)