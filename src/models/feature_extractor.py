import torch
import torch.nn as nn

from torchvision.models import (
    efficientnet_b4,
    EfficientNet_B4_Weights
)

class FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        # Load EfficientNet
        backbone = efficientnet_b4(
            weights=EfficientNet_B4_Weights.DEFAULT
        )

        # Keep only convolutional features (no classifier and no avg pooling)
        self.features = backbone.features

    # Add your freeze and unfreeze methods here
    def freeze(self):
        """Freezes all layers in the backbone features."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """Unfreezes all layers in the backbone features."""
        for param in self.features.parameters():
            param.requires_grad = True

    # Forward function
    def forward(self, x):
        feature_map = self.features(x)
        return feature_map