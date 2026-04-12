"""
src/models/metadata_encoder.py
--------------------------------
MLP encoder for patient metadata: age, sex, localization.

Input is a (B, 3) float32 tensor produced by SkinLesionDataset._encode_metadata():
    [age_norm, sex_idx, loc_idx]

The MLP progressively widens then projects to embedding_dim so the metadata
representation lives in the same space as the image and text embeddings before
cross-attention fusion.

Architecture:
    Linear(3, 64) → LayerNorm → GELU → Dropout
    → Linear(64, 128) → LayerNorm → GELU → Dropout
    → Linear(128, embedding_dim) → LayerNorm → GELU
    → (B, embedding_dim)
"""

import torch
import torch.nn as nn


class MetadataEncoder(nn.Module):
    """
    Three-layer MLP that projects scalar patient metadata into embedding space.

    Args:
        input_dim:     Number of metadata features (default 3: age, sex, loc).
        embedding_dim: Output dimension. Must match VisionEncoder and TextEncoder.
        dropout:       Dropout rate applied after each hidden activation.
    """

    def __init__(
        self,
        input_dim: int = 3,
        embedding_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.mlp = nn.Sequential(
            # Layer 1: expand
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(p=dropout),
            # Layer 2: widen
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            # Layer 3: project to embedding_dim
            nn.Linear(128, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, input_dim) float32 — [age_norm, sex_idx, loc_idx]
        Returns:
            (B, embedding_dim) float32
        """
        return self.mlp(x)
