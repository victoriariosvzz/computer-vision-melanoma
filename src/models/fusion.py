"""
src/models/fusion.py
---------------------
Cross-attention fusion module for multimodal skin lesion classification.

Why cross-attention instead of concatenation?
Cross-attention lets each modality attend to the others — the image influences
how text features are weighted and vice versa. This mirrors how a clinician
reasons: the dermoscopy image changes how they interpret the patient history,
and the clinical context shapes which image features they focus on.

Architecture:
    Stack modality embeddings: (B, 3, embedding_dim)
    Add learnable modality-type embeddings (image=0, text=1, metadata=2)
    TransformerEncoder: num_layers layers, num_heads heads, pre-norm, GELU
    Flatten: (B, 3, embedding_dim) → (B, 3 * embedding_dim)
    Project: Linear(3 * embedding_dim, embedding_dim) → LayerNorm → GELU → Dropout
    → (B, embedding_dim)

The module also returns per-layer attention weights for explainability —
which modality pairs attended to each other most strongly.
"""

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """
    Transformer-based cross-attention fusion over three modality embeddings.

    Args:
        embedding_dim: Dimension of each modality embedding (must be identical
                       across VisionEncoder, TextEncoder, MetadataEncoder).
        num_heads:     Number of attention heads. embedding_dim must be divisible
                       by num_heads.
        num_layers:    Number of TransformerEncoder layers.
        dropout:       Dropout applied after the final projection.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim

        # Learnable modality-type embeddings — tells the transformer which
        # token came from which modality (analogous to segment embeddings in BERT)
        self.modality_embeddings = nn.Embedding(3, embedding_dim)
        # Indices: 0=image, 1=text, 2=metadata (see forward())

        # Pre-norm transformer encoder (norm_first=True is the modern default
        # and trains more stably than post-norm)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # (B, seq, dim) convention throughout
            norm_first=True,    # pre-norm for better gradient flow
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,  # avoids a warning with small seq lengths
        )

        # Project flattened (3 * embedding_dim) → embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(3 * embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )

    def forward(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor,
        metadata_emb: torch.Tensor,
        return_attentions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            image_emb:    (B, embedding_dim) — from VisionEncoder
            text_emb:     (B, embedding_dim) — from TextEncoder
            metadata_emb: (B, embedding_dim) — from MetadataEncoder
            return_attentions: If True, also return per-layer attention weights.
        Returns:
            fused: (B, embedding_dim) float32
            attn_weights (optional): list of (B, num_heads, 3, 3) tensors,
                one per transformer layer — for SHAP/explainability.
        """
        B = image_emb.size(0)

        # Stack to (B, 3, embedding_dim)
        tokens = torch.stack([image_emb, text_emb, metadata_emb], dim=1)

        # Add modality-type embeddings
        modality_ids = torch.arange(3, device=image_emb.device)  # [0, 1, 2]
        tokens = tokens + self.modality_embeddings(modality_ids)  # broadcast over B

        if return_attentions:
            # Collect attention weights from each layer manually
            attn_weights: list[torch.Tensor] = []
            x = tokens
            for layer in self.transformer.layers:
                # TransformerEncoderLayer with need_weights=True
                x_norm = layer.norm1(x) if layer.norm_first else x
                attn_out, attn_w = layer.self_attn(
                    x_norm, x_norm, x_norm,
                    need_weights=True,
                    average_attn_weights=False,  # keep per-head weights
                )
                attn_weights.append(attn_w)  # (B, num_heads, 3, 3)
                # Complete the rest of the layer manually
                x = x + layer.dropout1(attn_out)
                if not layer.norm_first:
                    x = layer.norm1(x)
                x2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(
                    layer.norm2(x) if layer.norm_first else x
                ))))
                x = x + layer.dropout2(x2)
                if not layer.norm_first:
                    x = layer.norm2(x)
            fused_tokens = x
        else:
            fused_tokens = self.transformer(tokens)  # (B, 3, embedding_dim)

        # Flatten and project
        flat = fused_tokens.reshape(B, -1)           # (B, 3 * embedding_dim)
        fused = self.projection(flat)                # (B, embedding_dim)

        if return_attentions:
            return fused, attn_weights

        return fused
