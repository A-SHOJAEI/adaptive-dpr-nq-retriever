from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from adaptive_dpr_nq_retriever.training.encoders import BaseTextEncoder, build_encoder


class DualEncoderRetriever(nn.Module):
    """Dual-encoder retriever with optional shared query/passage encoder.

    Supports both symmetric (shared encoder) and asymmetric (separate query/passage
    encoders) configurations. The asymmetric mode is standard for DPR.
    """

    def __init__(
        self,
        encoder_cfg: dict[str, Any],
        shared_encoder: bool = False,
        query_encoder_cfg: dict[str, Any] | None = None,
        passage_encoder_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.shared_encoder = bool(shared_encoder)

        if query_encoder_cfg and passage_encoder_cfg:
            # Asymmetric DPR-style: separate query and passage encoders
            query_encoder = build_encoder(query_encoder_cfg)
            passage_encoder = build_encoder(passage_encoder_cfg)
        else:
            # Symmetric or shared encoder
            query_encoder = build_encoder(encoder_cfg)
            if self.shared_encoder:
                passage_encoder = query_encoder
            else:
                passage_encoder = build_encoder(encoder_cfg)

        self.query_encoder: BaseTextEncoder = query_encoder
        self.passage_encoder: BaseTextEncoder = passage_encoder

    def encode_queries(self, texts: list[str], device: torch.device) -> torch.Tensor:
        embeds = self.query_encoder.encode_texts(texts, device=device)
        return F.normalize(embeds, p=2, dim=-1)

    def encode_passages(self, texts: list[str], device: torch.device) -> torch.Tensor:
        embeds = self.passage_encoder.encode_texts(texts, device=device)
        return F.normalize(embeds, p=2, dim=-1)

    @property
    def output_dim(self) -> int:
        return int(self.query_encoder.output_dim)
