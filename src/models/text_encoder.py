"""
src/models/text_encoder.py
---------------------------
BioClinicalBERT text encoder for synthetic clinical notes.

Pretrained on MIMIC-III clinical notes — understands medical abbreviations
and dermatology language better than general-domain BERT. Domain pretraining
matters more than model size for clinical text.

Architecture:
    BioClinicalBERT (emilyalsentzer/Bio_ClinicalBERT)
        → CLS token pooling  [hidden_size=768]
        → (B, 768)
    Projection head:
        Dropout(0.2) → Linear(768, embedding_dim) → LayerNorm → GELU
        → (B, embedding_dim)

Explainability:
    forward() returns (embedding, attentions) when return_attentions=True.
    attentions is a tuple of per-layer attention tensors from the last
    transformer layer — used by the explainability pipeline to highlight
    which note tokens influenced the prediction.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """
    BioClinicalBERT encoder with projection head.

    Args:
        model_name:    HuggingFace model identifier.
        embedding_dim: Output dimension. Must match VisionEncoder and MetadataEncoder.
        dropout:       Dropout rate before the projection linear layer.
        freeze_bert:   If True, freeze all BERT weights (useful for phase-1 training
                       when only the projection and fusion are trained).
    """

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        embedding_dim: int = 512,
        dropout: float = 0.2,
        freeze_bert: bool = False,
    ) -> None:
        super().__init__()

        # output_attentions=True makes the model return per-layer attention
        # weights on every forward pass (small overhead, needed for explainability)
        self.bert = AutoModel.from_pretrained(
            model_name,
            output_attentions=True,
        )
        bert_hidden: int = self.bert.config.hidden_size  # 768 for BioClinicalBERT

        self.projection = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(bert_hidden, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        self.embedding_dim = embedding_dim

        if freeze_bert:
            self.freeze()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attentions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple]:
        """
        Args:
            input_ids:        (B, L) int64
            attention_mask:   (B, L) int64 — 1 for real tokens, 0 for padding
            return_attentions: If True, also return last-layer attention weights.
        Returns:
            embedding: (B, embedding_dim) float32
            attentions (optional): tuple of (B, num_heads, L, L) tensors,
                       one per transformer layer — last element is the final layer.
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # CLS token is the first token in the sequence — standard BERT pooling
        cls_hidden = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        embedding = self.projection(cls_hidden)           # (B, embedding_dim)

        if return_attentions:
            return embedding, outputs.attentions

        return embedding

    def freeze(self) -> None:
        """Freeze all BERT weights — projection head remains trainable."""
        for param in self.bert.parameters():
            param.requires_grad = False
        for param in self.projection.parameters():
            param.requires_grad = True

    def unfreeze(self) -> None:
        """Unfreeze all weights for full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def get_bert_params(self) -> list[nn.Parameter]:
        return list(self.bert.parameters())

    def get_projection_params(self) -> list[nn.Parameter]:
        return list(self.projection.parameters())
