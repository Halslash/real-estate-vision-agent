
"""DINOv2 + property metadata fusion classifier."""
from __future__ import annotations

import torch
from torch import nn

from src.backbones import create_backbone_model


class MultimodalFusionModel(nn.Module):
    def __init__(
        self,
        num_cities: int,
        num_numeric: int = 2,
        num_classes: int = 3,
        city_embedding_dim: int = 16,
        hidden_dim: int = 256,
        dropout: float = 0.35,
        architecture: str = "dinov2_vitb14",
        pretrained: bool = True,
        image_size: int = 224,
    ):
        super().__init__()

        self.visual = create_backbone_model(
            architecture=architecture,
            num_outputs=num_classes,
            pretrained=pretrained,
            image_size=image_size,
            dropout=0.0,
        )

        # Remove the original image-only classifier: use visual features.
        self.image_dim = self.visual.feat_dim
        self.visual.head = nn.Identity()

        self.city_embedding = nn.Embedding(
            num_embeddings=max(1, num_cities + 1),
            embedding_dim=city_embedding_dim,
            padding_idx=0,
        )

        self.metadata_encoder = nn.Sequential(
            nn.Linear(num_numeric + city_embedding_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fusion = nn.Sequential(
            nn.Linear(self.image_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def freeze_visual(self) -> None:
        for parameter in self.visual.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_visual_last_blocks(self, number_of_blocks: int = 2) -> None:
        """Unfreeze the final visual transformer blocks and final norm."""
        self.freeze_visual()

        stages = list(self.visual.stages)
        if not stages:
            raise RuntimeError("Visual backbone exposes no stages.")

        count = max(1, min(number_of_blocks, len(stages)))
        for stage in stages[-count:]:
            for parameter in stage.parameters():
                parameter.requires_grad = True

        # DINOv2 final norm is outside .blocks.
        norm = getattr(self.visual.backbone, "norm", None)
        if norm is not None:
            for parameter in norm.parameters():
                parameter.requires_grad = True

    def forward(
        self,
        images: torch.Tensor,
        numeric_features: torch.Tensor,
        city_indices: torch.Tensor,
    ) -> torch.Tensor:
        image_features = self.visual.forward_features(images)

        if image_features.ndim > 2:
            image_features = image_features.flatten(1)

        city_features = self.city_embedding(city_indices)

        metadata = torch.cat(
            [numeric_features, city_features], dim=1
        )
        metadata_features = self.metadata_encoder(metadata)

        combined = torch.cat(
            [image_features, metadata_features], dim=1
        )

        return self.fusion(combined)
