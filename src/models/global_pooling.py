import torch
import torch.nn as nn

class GlobalPooling(nn.Module):

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return x