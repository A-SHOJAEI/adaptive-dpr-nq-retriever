from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class BaseTextEncoder(nn.Module, ABC):
    """Common interface for text encoders used by the dual encoder."""

    output_dim: int

    @abstractmethod
    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        raise NotImplementedError


class HashingEncoder(BaseTextEncoder):
    """Fast fully local encoder for unit tests and development."""

    def __init__(
        self,
        vocab_size: int = 50000,
        embedding_dim: int = 128,
        output_dim: int = 128,
        max_tokens: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_tokens = int(max_tokens)
        self.embedding = nn.EmbeddingBag(self.vocab_size, int(embedding_dim), mode="mean")
        self.projection = nn.Linear(int(embedding_dim), int(output_dim))
        self.norm = nn.LayerNorm(int(output_dim))
        self.output_dim = int(output_dim)

    def _token_to_id(self, token: str) -> int:
        return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.vocab_size

    def _text_to_ids(self, text: str) -> list[int]:
        tokens = text.lower().split()[: self.max_tokens]
        if not tokens:
            return [0]
        return [self._token_to_id(t) for t in tokens]

    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        flat_ids: list[int] = []
        offsets: list[int] = [0]
        for text in texts:
            ids = self._text_to_ids(text)
            flat_ids.extend(ids)
            offsets.append(offsets[-1] + len(ids))

        ids_tensor = torch.tensor(flat_ids, dtype=torch.long, device=device)
        offsets_tensor = torch.tensor(offsets[:-1], dtype=torch.long, device=device)

        embedded = self.embedding(ids_tensor, offsets_tensor)
        projected = self.projection(embedded)
        return self.norm(projected)


class BertEncoder(BaseTextEncoder):
    """Transformer encoder wrapper for BERT-style models."""

    def __init__(self, model_name: str, max_length: int = 128) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = int(max_length)
        self.output_dim = int(self.model.config.hidden_size)

    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = self.model(**batch)
        return outputs.last_hidden_state[:, 0, :]


class DPREncoder(BaseTextEncoder):
    """Wrapper for Facebook's pretrained DPR encoders.

    Uses the official DPR question/context encoders from HuggingFace:
    - facebook/dpr-question_encoder-single-nq-base
    - facebook/dpr-ctx_encoder-single-nq-base
    """

    def __init__(self, model_name: str, max_length: int = 256) -> None:
        super().__init__()
        from transformers import DPRContextEncoder, DPRQuestionEncoder, AutoTokenizer

        self.max_length = int(max_length)

        if "question" in model_name.lower() or "query" in model_name.lower():
            self.model = DPRQuestionEncoder.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.model = DPRContextEncoder.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.output_dim = 768  # DPR uses BERT-base which outputs 768-dim

    def encode_texts(self, texts: list[str], device: torch.device) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = self.model(**batch)
        return outputs.pooler_output


def build_encoder(encoder_cfg: dict[str, Any]) -> BaseTextEncoder:
    encoder_type = encoder_cfg.get("type", "hashing")
    if encoder_type == "hashing":
        return HashingEncoder(
            vocab_size=encoder_cfg.get("vocab_size", 50000),
            embedding_dim=encoder_cfg.get("embedding_dim", 128),
            output_dim=encoder_cfg.get("output_dim", 128),
            max_tokens=encoder_cfg.get("max_tokens", 64),
        )
    if encoder_type == "bert":
        model_name = encoder_cfg.get("model_name", "bert-base-uncased")
        return BertEncoder(
            model_name=model_name,
            max_length=encoder_cfg.get("max_length", 128),
        )
    if encoder_type == "dpr":
        model_name = encoder_cfg.get("model_name")
        if not model_name:
            raise ValueError("DPR encoder requires model_name in config")
        return DPREncoder(
            model_name=model_name,
            max_length=encoder_cfg.get("max_length", 256),
        )
    raise ValueError(f"Unsupported encoder type: {encoder_type}")
