from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch.utils.data import Dataset


@dataclass
class TrainRecord:
    query_id: str
    question: str
    answers: list[str]
    positive_text: str
    hard_negative_texts: list[str]
    adv_negative_texts: list[str]


class RetrievalTrainDataset(Dataset[TrainRecord]):
    """In-memory retrieval dataset for DPR-style contrastive training."""

    def __init__(self, train_rows: list[dict[str, Any]], corpus: list[dict[str, Any]]) -> None:
        super().__init__()
        self.corpus_by_id = {
            str(p["id"]): f"{p.get('title', '').strip()}. {p.get('text', '').strip()}".strip(" .")
            for p in corpus
        }
        self.records: list[TrainRecord] = []

        for row in train_rows:
            positive_text = self._resolve_positive_text(row)
            if not positive_text:
                # Skip malformed rows.
                continue
            record = TrainRecord(
                query_id=str(row.get("id", "")),
                question=str(row.get("question", "")).strip(),
                answers=[str(a) for a in row.get("answers", [])],
                positive_text=positive_text,
                hard_negative_texts=self._resolve_texts(row, "hard_negative_passage_ids", "hard_negative_texts"),
                adv_negative_texts=self._resolve_texts(row, "adv_negative_passage_ids", "adv_negative_texts"),
            )
            if record.question:
                self.records.append(record)

    def _resolve_positive_text(self, row: dict[str, Any]) -> str:
        pos_ids = [str(x) for x in row.get("positive_passage_ids", [])]
        for pid in pos_ids:
            text = self.corpus_by_id.get(pid)
            if text:
                return text
        pos_texts = [str(x).strip() for x in row.get("positive_texts", []) if str(x).strip()]
        if pos_texts:
            return pos_texts[0]
        return ""

    def _resolve_texts(self, row: dict[str, Any], id_key: str, text_key: str) -> list[str]:
        texts: list[str] = []
        for pid in row.get(id_key, []):
            text = self.corpus_by_id.get(str(pid))
            if text:
                texts.append(text)
        for text in row.get(text_key, []):
            t = str(text).strip()
            if t:
                texts.append(t)
        # Preserve order while deduplicating.
        return list(dict.fromkeys(texts))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> TrainRecord:
        return self.records[idx]
