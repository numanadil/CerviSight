import torch
import torch.nn as nn

from .feature_extractor import FeatureExtractor
from .shared_projection import SharedProjection
from .global_pooling import GlobalPooling

from .clinical_modules import (

    AcetowhiteModule,
    LesionMarginModule,
    LesionSizeModule,
    SCJModule,
    SurfaceModule,
    BleedingModule

)

class BaselineModel(nn.Module):

    def __init__(self, freeze_encoder=True):

        super().__init__()

        self.pool = GlobalPooling()

        # Instantiate Everything
        self.feature_extractor = FeatureExtractor()

        # Configure initial encoder freezing state automatically
        if freeze_encoder:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
                
        self.shared_projection = SharedProjection()
        self.acetowhite = AcetowhiteModule()
        self.margin = LesionMarginModule()
        self.size = LesionSizeModule()
        self.scj = SCJModule()
        self.surface = SurfaceModule()
        self.bleeding = BleedingModule()

    @property
    def task_names(self):
        """
        Returns the clinical task names predicted by the model.

        This keeps the inference pipeline independent of the
        BaselineModel implementation. Any future model that
        predicts the same tasks only needs to expose this
        property.
        """
        return [
            "acetowhite",
            "lesion_margin",
            "lesion_size",
            "scj",
            "surface_lesion",
            "contact_bleeding",
        ]

    # Freeze Function
    def freeze_encoder(self):
        self.feature_extractor.freeze()

    # Unfreeze Function
    def unfreeze_encoder(self):
        self.feature_extractor.unfreeze()

    def forward(self, pre_image, post_image):

        # Extract features from both images
        pre_feature = self.feature_extractor(pre_image)
        post_feature = self.feature_extractor(post_image)

        # Average Pooling
        pre_feature = self.pool(pre_feature)
        post_feature = self.pool(post_feature)

        # Image flattening
        pre_feature = torch.flatten(pre_feature, 1)
        post_feature = torch.flatten(post_feature, 1)

        # Concatenate features along the channel/feature dimension
        feature = torch.cat(
            [pre_feature, post_feature],
            dim=1
        )

        # Apply shared projection
        feature = self.shared_projection(feature)

        # Return Dictionary of COMs
        return {
            "acetowhite":
                self.acetowhite(feature),
            "lesion_margin":
                self.margin(feature),
            "lesion_size":
                self.size(feature),
            "scj":
                self.scj(feature),
            "surface_lesion":
                self.surface(feature),
            "contact_bleeding":
                self.bleeding(feature)
        }