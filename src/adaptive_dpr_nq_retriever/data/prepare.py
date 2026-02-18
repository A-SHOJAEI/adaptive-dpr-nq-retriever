"""Prepare Natural Questions data for retrieval experiments.

Downloads DPR-formatted NQ biencoder data from Facebook's public URLs,
extracts passages and query-passage pairs, and writes processed JSONL files
for the pipeline.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import random
import urllib.request
from pathlib import Path
from typing import Any

from adaptive_dpr_nq_retriever.utils.io import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

DPR_DEV_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-dev.json.gz"
DPR_TRAIN_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-train.json.gz"


def _download_if_needed(url: str, dest: Path) -> Path:
    """Download a file if it doesn't already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info(f"Already downloaded: {dest}")
        return dest
    logger.info(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, str(dest))
    logger.info(f"Downloaded {dest.stat().st_size} bytes")
    return dest


def _load_dpr_json_gz(path: Path) -> list[dict[str, Any]]:
    """Load a gzipped JSON file."""
    logger.info(f"Loading {path}...")
    with gzip.open(str(path), "rt", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} records from {path.name}")
    return data


def _build_corpus_and_queries(
    dpr_data: list[dict[str, Any]],
    max_queries: int,
    max_corpus_passages: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Extract corpus passages and query records from DPR biencoder data.

    For each query, we include all its positive passages in the corpus.
    We also include hard negative passages up to max_corpus_passages.
    """
    rng = random.Random(seed)

    # First pass: collect all positive passages and build query list
    corpus_by_id: dict[str, dict] = {}
    queries = []

    # Shuffle and take a subset of queries
    indices = list(range(len(dpr_data)))
    rng.shuffle(indices)

    for idx in indices[:max_queries]:
        row = dpr_data[idx]
        question = row["question"]
        answers = row.get("answers", [])
        positive_ctxs = row.get("positive_ctxs", [])
        hard_negative_ctxs = row.get("hard_negative_ctxs", [])

        if not positive_ctxs or not answers:
            continue

        # Add all positive passages to corpus
        positive_ids = []
        positive_texts = []
        for ctx in positive_ctxs:
            pid = str(ctx["passage_id"])
            corpus_by_id[pid] = {
                "id": pid,
                "title": ctx.get("title", ""),
                "text": ctx.get("text", ""),
            }
            positive_ids.append(pid)
            positive_texts.append(f"{ctx.get('title', '')}. {ctx.get('text', '')}".strip(". "))

        # Add hard negative passages to corpus
        hard_neg_ids = []
        hard_neg_texts = []
        for ctx in hard_negative_ctxs:
            pid = str(ctx["passage_id"])
            corpus_by_id[pid] = {
                "id": pid,
                "title": ctx.get("title", ""),
                "text": ctx.get("text", ""),
            }
            hard_neg_ids.append(pid)
            hard_neg_texts.append(f"{ctx.get('title', '')}. {ctx.get('text', '')}".strip(". "))

        queries.append({
            "id": str(idx),
            "question": question,
            "answers": answers,
            "positive_passage_ids": positive_ids,
            "positive_texts": positive_texts,
            "hard_negative_passage_ids": hard_neg_ids,
            "hard_negative_texts": hard_neg_texts,
            "adv_negative_passage_ids": [],
            "adv_negative_texts": [],
        })

    # If corpus is too large, keep all positive passages and sample negatives
    if len(corpus_by_id) > max_corpus_passages:
        positive_pids = set()
        for q in queries:
            positive_pids.update(q["positive_passage_ids"])

        other_pids = [pid for pid in corpus_by_id if pid not in positive_pids]
        rng.shuffle(other_pids)
        keep_others = max_corpus_passages - len(positive_pids)
        keep_pids = positive_pids | set(other_pids[:max(0, keep_others)])

        corpus_by_id = {pid: p for pid, p in corpus_by_id.items() if pid in keep_pids}

        # Update query hard_negative_passage_ids to only include passages in corpus
        for q in queries:
            q["hard_negative_passage_ids"] = [
                pid for pid in q["hard_negative_passage_ids"] if pid in corpus_by_id
            ]
            q["hard_negative_texts"] = [
                corpus_by_id[pid]["text"]
                for pid in q["hard_negative_passage_ids"]
                if pid in corpus_by_id
            ]

    corpus = list(corpus_by_id.values())
    return corpus, queries


def prepare_data(config: dict[str, Any]) -> None:
    """Prepare NQ data and write processed files."""
    processed_dir = Path(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(config["paths"]["raw_data_dir"])

    data_cfg = config.get("data", {})
    mode = data_cfg.get("mode", "dpr")
    seed = config.get("runtime", {}).get("seed", 42)

    if mode == "fixtures":
        fixtures = config.get("fixtures", {})
        corpus = read_jsonl(Path(fixtures["corpus"]))
        train = read_jsonl(Path(fixtures["train"]))
        dev = read_jsonl(Path(fixtures["dev"]))
        test = read_jsonl(Path(fixtures["test"]))
    else:
        max_train = data_cfg.get("max_train_queries", 2000)
        max_dev = data_cfg.get("max_dev_queries", 500)
        max_passages = data_cfg.get("max_passages", 15000)

        # Download DPR data
        dev_gz = _download_if_needed(DPR_DEV_URL, raw_dir / "biencoder-nq-dev.json.gz")
        dpr_dev = _load_dpr_json_gz(dev_gz)

        train_gz_path = raw_dir / "biencoder-nq-train.json.gz"
        if data_cfg.get("train_data_path"):
            # Allow pointing to a pre-downloaded file
            train_gz_path = Path(data_cfg["train_data_path"])
        else:
            train_gz_path = _download_if_needed(DPR_TRAIN_URL, train_gz_path)
        dpr_train = _load_dpr_json_gz(train_gz_path)

        # Build train split from DPR train data
        logger.info(f"Building train split (max {max_train} queries, max {max_passages} passages)...")
        train_corpus, train = _build_corpus_and_queries(
            dpr_train, max_queries=max_train, max_corpus_passages=max_passages, seed=seed,
        )

        # Build dev and test splits from DPR dev data
        logger.info(f"Building dev/test splits (max {max_dev} queries each)...")
        dev_test_corpus, dev_test_queries = _build_corpus_and_queries(
            dpr_dev, max_queries=max_dev * 2, max_corpus_passages=max_passages, seed=seed + 1,
        )

        # Split dev_test into dev and test
        mid = len(dev_test_queries) // 2
        dev = dev_test_queries[:mid]
        test = dev_test_queries[mid:]

        # Merge corpora (train corpus + dev/test corpus)
        corpus_by_id = {}
        for p in train_corpus:
            corpus_by_id[p["id"]] = p
        for p in dev_test_corpus:
            corpus_by_id[p["id"]] = p
        corpus = list(corpus_by_id.values())

        logger.info(f"Final corpus: {len(corpus)} passages")
        logger.info(f"Train: {len(train)} queries, Dev: {len(dev)} queries, Test: {len(test)} queries")

    write_jsonl(processed_dir / "corpus.jsonl", corpus)
    write_jsonl(processed_dir / "train.jsonl", train)
    write_jsonl(processed_dir / "dev.jsonl", dev)
    write_jsonl(processed_dir / "test.jsonl", test)

    meta = {
        "mode": mode,
        "corpus_size": len(corpus),
        "train_size": len(train),
        "dev_size": len(dev),
        "test_size": len(test),
    }
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    meta_path = artifacts_dir / "prepared_data_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Data prepared and written to {processed_dir}")


def load_processed(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load processed JSONL files into memory."""
    processed_dir = Path(config["paths"]["processed_data_dir"])
    data: dict[str, list[dict[str, Any]]] = {}
    data["corpus"] = read_jsonl(processed_dir / "corpus.jsonl")
    data["train"] = read_jsonl(processed_dir / "train.jsonl")
    data["dev"] = read_jsonl(processed_dir / "dev.jsonl")
    data["test"] = read_jsonl(processed_dir / "test.jsonl")
    return data
