#!/usr/bin/env python3
"""Run the full adaptive DPR retrieval experiment on Natural Questions.

This script:
1. Downloads DPR-formatted NQ data (biencoder dev split from Facebook)
2. Builds a corpus of real Wikipedia passages
3. Evaluates BM25 baseline retrieval
4. Evaluates pretrained DPR (facebook/dpr-*-single-nq-base) retrieval
5. Fine-tunes DPR with curriculum hard-negative training
6. Evaluates the fine-tuned model
7. Generates results report

Usage:
    python run_experiment.py [--config configs/nq_experiment.yaml]
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import logging
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "max_dev_queries": 500,
        "max_test_queries": 500,
        "max_train_queries": 2000,
        "max_corpus_passages": 15000,
    },
    "runtime": {
        "seed": 42,
        "use_cuda": True,
    },
    "model": {
        "query_encoder": "facebook/dpr-question_encoder-single-nq-base",
        "ctx_encoder": "facebook/dpr-ctx_encoder-single-nq-base",
        "max_length": 256,
    },
    "training": {
        "batch_size": 16,
        "max_steps": 200,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "temperature": 0.05,
        "curriculum": {
            "phases": [
                {"name": "inbatch", "fraction": 0.34},
                {"name": "static_hard", "fraction": 0.33},
                {"name": "adversarial_hard", "fraction": 0.33},
            ]
        },
    },
    "evaluation": {
        "topk": 100,
        "reader_topk": 20,
        "encode_batch_size": 64,
        "bootstrap_trials": 1000,
    },
    "paths": {
        "artifacts_dir": "artifacts",
        "checkpoints_dir": "artifacts/checkpoints",
        "indexes_dir": "artifacts/indexes",
    },
}

DPR_DEV_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-dev.json.gz"
DPR_TRAIN_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/biencoder-nq-train.json.gz"

# ──────────────────────────────────────────────────────────────────────
# Data Preparation
# ──────────────────────────────────────────────────────────────────────

def download_if_needed(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info(f"Found cached: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    logger.info(f"Downloading {url}...")
    urllib.request.urlretrieve(url, str(dest))
    logger.info(f"Downloaded {dest.stat().st_size / 1e6:.1f} MB -> {dest}")
    return dest


def load_dpr_json_gz(path: Path) -> list[dict]:
    logger.info(f"Loading {path.name}...")
    with gzip.open(str(path), "rt", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} records")
    return data


def build_corpus_and_queries(
    dpr_data: list[dict],
    max_queries: int,
    max_corpus: int,
    seed: int,
) -> tuple[dict[str, dict], list[dict]]:
    """Build passage corpus and query list from DPR biencoder data."""
    rng = random.Random(seed)
    indices = list(range(len(dpr_data)))
    rng.shuffle(indices)

    corpus: dict[str, dict] = {}
    queries = []

    for idx in indices:
        if len(queries) >= max_queries:
            break

        row = dpr_data[idx]
        question = row["question"]
        answers = row.get("answers", [])
        pos_ctxs = row.get("positive_ctxs", [])
        hard_neg_ctxs = row.get("hard_negative_ctxs", [])

        if not pos_ctxs or not answers:
            continue

        pos_ids = []
        for ctx in pos_ctxs:
            pid = str(ctx["passage_id"])
            corpus[pid] = {"id": pid, "title": ctx.get("title", ""), "text": ctx.get("text", "")}
            pos_ids.append(pid)

        hn_ids = []
        for ctx in hard_neg_ctxs:
            pid = str(ctx["passage_id"])
            corpus[pid] = {"id": pid, "title": ctx.get("title", ""), "text": ctx.get("text", "")}
            hn_ids.append(pid)

        queries.append({
            "id": str(idx),
            "question": question,
            "answers": answers,
            "positive_passage_ids": pos_ids,
            "hard_negative_passage_ids": hn_ids,
        })

    # Trim corpus if too large
    if len(corpus) > max_corpus:
        positive_pids = set()
        for q in queries:
            positive_pids.update(q["positive_passage_ids"])

        other_pids = [pid for pid in corpus if pid not in positive_pids]
        rng.shuffle(other_pids)
        keep_n = max(0, max_corpus - len(positive_pids))
        keep_pids = positive_pids | set(other_pids[:keep_n])
        corpus = {pid: p for pid, p in corpus.items() if pid in keep_pids}

        for q in queries:
            q["hard_negative_passage_ids"] = [
                pid for pid in q["hard_negative_passage_ids"] if pid in corpus
            ]

    logger.info(f"Built corpus={len(corpus)} passages, queries={len(queries)}")
    return corpus, queries


def prepare_data(config: dict) -> dict:
    """Download and prepare all data splits. Returns dict with corpus, train, dev, test."""
    data_cfg = config["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    seed = config["runtime"]["seed"]

    # Download DPR data
    dev_path = download_if_needed(DPR_DEV_URL, raw_dir / "biencoder-nq-dev.json.gz")
    train_path = download_if_needed(DPR_TRAIN_URL, raw_dir / "biencoder-nq-train.json.gz")

    dpr_dev = load_dpr_json_gz(dev_path)
    dpr_train = load_dpr_json_gz(train_path)

    # Build train queries + corpus from DPR train
    logger.info("Building train split...")
    train_corpus, train_queries = build_corpus_and_queries(
        dpr_train,
        max_queries=data_cfg["max_train_queries"],
        max_corpus=data_cfg["max_corpus_passages"],
        seed=seed,
    )

    # Build dev + test from DPR dev
    max_eval = data_cfg["max_dev_queries"] + data_cfg["max_test_queries"]
    logger.info("Building dev/test splits...")
    eval_corpus, eval_queries = build_corpus_and_queries(
        dpr_dev,
        max_queries=max_eval,
        max_corpus=data_cfg["max_corpus_passages"],
        seed=seed + 1,
    )

    mid = len(eval_queries) // 2
    dev_queries = eval_queries[:mid]
    test_queries = eval_queries[mid:]

    # Merge corpora
    merged_corpus = {**train_corpus, **eval_corpus}

    # For evaluation, we need to ensure positive passages are in the merged corpus
    # (they should be by construction)
    corpus_list = list(merged_corpus.values())

    logger.info(
        f"Final: corpus={len(corpus_list)}, train={len(train_queries)}, "
        f"dev={len(dev_queries)}, test={len(test_queries)}"
    )

    # Save processed data
    processed_dir = Path(data_cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(processed_dir / "corpus.jsonl", corpus_list)
    _write_jsonl(processed_dir / "train.jsonl", train_queries)
    _write_jsonl(processed_dir / "dev.jsonl", dev_queries)
    _write_jsonl(processed_dir / "test.jsonl", test_queries)

    return {
        "corpus": corpus_list,
        "train": train_queries,
        "dev": dev_queries,
        "test": test_queries,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ──────────────────────────────────────────────────────────────────────
# Encoding
# ──────────────────────────────────────────────────────────────────────

def load_dpr_models(config: dict, device: torch.device):
    """Load pretrained DPR question and context encoders."""
    from transformers import DPRQuestionEncoder, DPRContextEncoder, AutoTokenizer

    model_cfg = config["model"]
    q_name = model_cfg["query_encoder"]
    c_name = model_cfg["ctx_encoder"]

    logger.info(f"Loading question encoder: {q_name}")
    q_tokenizer = AutoTokenizer.from_pretrained(q_name)
    q_model = DPRQuestionEncoder.from_pretrained(q_name).to(device)

    logger.info(f"Loading context encoder: {c_name}")
    c_tokenizer = AutoTokenizer.from_pretrained(c_name)
    c_model = DPRContextEncoder.from_pretrained(c_name).to(device)

    return q_tokenizer, q_model, c_tokenizer, c_model


@torch.no_grad()
def encode_texts(
    tokenizer,
    model,
    texts: list[str],
    batch_size: int,
    device: torch.device,
    desc: str = "Encoding",
) -> np.ndarray:
    """Encode texts using a DPR encoder. Returns L2-normalized embeddings."""
    model.eval()
    all_embs = []

    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        embs = outputs.pooler_output
        embs = F.normalize(embs, p=2, dim=-1)
        all_embs.append(embs.cpu().numpy())

    return np.concatenate(all_embs, axis=0).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────
# Retrieval (BM25 + Dense)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    ranked_ids: list[str]
    latency_ms: float


class BM25Retriever:
    def __init__(self, corpus: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.ids = [str(p["id"]) for p in corpus]
        self.texts = [f"{p.get('title', '')} {p.get('text', '')}".strip() for p in corpus]
        tokenized = [t.lower().split() for t in self.texts]
        self.index = BM25Okapi(tokenized)
        self.approx_bytes = sum(len(t.encode()) for t in self.texts)

    def search(self, query: str, topk: int) -> SearchResult:
        start = time.perf_counter()
        scores = self.index.get_scores(query.lower().split())
        order = np.argsort(scores)[::-1][:topk]
        latency = (time.perf_counter() - start) * 1000.0
        return SearchResult([self.ids[int(i)] for i in order], latency)


class DenseRetriever:
    def __init__(self, embeddings: np.ndarray, ids: list[str]) -> None:
        import faiss

        self.ids = ids
        self.embeddings = embeddings.astype(np.float32)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(self.embeddings)
        self.approx_bytes = len(faiss.serialize_index(self.index))

    def search(self, query_embedding: np.ndarray, topk: int) -> SearchResult:
        start = time.perf_counter()
        q = query_embedding.astype(np.float32).reshape(1, -1)
        _, idx = self.index.search(q, topk)
        ranked = [self.ids[int(i)] for i in idx[0] if i >= 0]
        latency = (time.perf_counter() - start) * 1000.0
        return SearchResult(ranked, latency)


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────

def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p = n / len(pred_toks)
    r = n / len(gold_toks)
    return 2 * p * r / (p + r)


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def best_em_f1(pred: str, answers: list[str]) -> tuple[float, float]:
    if not answers:
        return 0.0, 0.0
    em = max(exact_match(pred, a) for a in answers if a)
    f1 = max(token_f1(pred, a) for a in answers if a)
    return em, f1


_CAPITALIZED = re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})")
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def fixed_reader(question: str, passages: list[str]) -> str:
    """Simple heuristic reader that extracts answer spans from passages."""
    q = question.lower().strip()
    if not passages:
        return ""

    for p in passages:
        if "when" in q:
            m = _YEAR.search(p)
            if m:
                return m.group(1)
        if "who" in q:
            m = _CAPITALIZED.search(p)
            if m:
                return m.group(1)
        if "where" in q:
            m = _CAPITALIZED.search(p)
            if m:
                return m.group(1)

    first = passages[0].split(".")[0]
    return " ".join(first.split()[:8]).strip()


def compute_retrieval_metrics(
    ranked_ids_list: list[list[str]],
    positives_list: list[set[str]],
) -> dict[str, float]:
    """Compute Recall@K and MRR@10."""
    ks = [5, 20, 50, 100]
    recalls = {k: [] for k in ks}
    mrr10 = []

    for pred_ids, gold in zip(ranked_ids_list, positives_list):
        if not gold:
            continue
        for k in ks:
            hit = any(pid in gold for pid in pred_ids[:k])
            recalls[k].append(1.0 if hit else 0.0)

        rr = 0.0
        for idx, pid in enumerate(pred_ids[:10], 1):
            if pid in gold:
                rr = 1.0 / idx
                break
        mrr10.append(rr)

    out = {f"recall@{k}": float(np.mean(v)) if v else 0.0 for k, v in recalls.items()}
    out["mrr@10"] = float(np.mean(mrr10)) if mrr10 else 0.0
    out["eligible_queries"] = len(mrr10)
    return out


def evaluate_retriever(
    retriever,
    queries: list[dict],
    corpus_by_id: dict[str, str],
    topk: int,
    reader_topk: int,
    query_embeddings: np.ndarray | None = None,
    desc: str = "",
) -> dict[str, Any]:
    """Evaluate a retriever on a set of queries."""
    all_ranked = []
    all_positives = []
    latencies = []
    em_scores = []
    f1_scores = []

    for i, q in enumerate(tqdm(queries, desc=f"Eval {desc}", leave=False)):
        if query_embeddings is not None:
            result = retriever.search(query_embeddings[i], topk=topk)
        else:
            result = retriever.search(q["question"], topk=topk)

        all_ranked.append(result.ranked_ids)
        all_positives.append(set(str(x) for x in q.get("positive_passage_ids", [])))
        latencies.append(result.latency_ms)

        passages = [corpus_by_id[pid] for pid in result.ranked_ids[:reader_topk] if pid in corpus_by_id]
        pred = fixed_reader(q["question"], passages)
        em, f1 = best_em_f1(pred, q.get("answers", []))
        em_scores.append(em)
        f1_scores.append(f1)

    metrics = compute_retrieval_metrics(all_ranked, all_positives)
    metrics["latency_p95_ms"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    metrics["latency_avg_ms"] = float(np.mean(latencies)) if latencies else 0.0
    metrics["qps"] = 1000.0 / max(metrics["latency_avg_ms"], 1e-8)
    metrics["qa_em"] = float(np.mean(em_scores)) if em_scores else 0.0
    metrics["qa_f1"] = float(np.mean(f1_scores)) if f1_scores else 0.0
    metrics["per_query_recall20"] = [
        1.0 if any(pid in gold for pid in pred[:20]) else 0.0
        for pred, gold in zip(all_ranked, all_positives) if gold
    ]
    return metrics


# ──────────────────────────────────────────────────────────────────────
# Curriculum Training
# ──────────────────────────────────────────────────────────────────────

def curriculum_phase(step: int, total_steps: int, phases: list[dict]) -> str:
    """Determine which curriculum phase we're in."""
    consumed = 0
    for i, phase in enumerate(phases):
        frac = phase["fraction"]
        if i == len(phases) - 1:
            length = total_steps - consumed
        else:
            length = max(1, int(round(total_steps * frac)))
        consumed += length
        if step < consumed:
            return phase["name"]
    return phases[-1]["name"]


def train_curriculum(
    q_tokenizer, q_model, c_tokenizer, c_model,
    train_queries: list[dict],
    corpus_by_id: dict[str, str],
    config: dict,
    device: torch.device,
    training_mode: str = "curriculum",
) -> tuple:
    """Fine-tune DPR encoders with curriculum hard-negative training.

    Returns (q_model, c_model) after training.
    """
    train_cfg = config["training"]
    batch_size = train_cfg["batch_size"]
    max_steps = train_cfg["max_steps"]
    lr = train_cfg["learning_rate"]
    temperature = train_cfg["temperature"]
    phases = train_cfg["curriculum"]["phases"]
    seed = config["runtime"]["seed"]

    q_model.train()
    c_model.train()

    # Combine parameters from both encoders
    optimizer = AdamW(
        list(q_model.parameters()) + list(c_model.parameters()),
        lr=lr,
        weight_decay=train_cfg["weight_decay"],
    )

    # Build training data: list of (question, positive_text, [hard_neg_texts])
    rng = random.Random(seed)
    corpus_texts = list(corpus_by_id.values())
    train_records = []
    for q in train_queries:
        pos_ids = q["positive_passage_ids"]
        hn_ids = q.get("hard_negative_passage_ids", [])
        pos_text = corpus_by_id.get(pos_ids[0], "") if pos_ids else ""
        if not pos_text:
            continue
        hn_texts = [corpus_by_id[pid] for pid in hn_ids if pid in corpus_by_id]
        train_records.append({
            "question": q["question"],
            "positive_text": pos_text,
            "hard_negative_texts": hn_texts,
        })

    if not train_records:
        logger.warning("No valid training records found")
        return q_model, c_model

    logger.info(f"Training with {len(train_records)} records, {max_steps} steps, mode={training_mode}")

    losses = []
    step = 0

    while step < max_steps:
        rng.shuffle(train_records)
        for batch_start in range(0, len(train_records), batch_size):
            if step >= max_steps:
                break

            batch = train_records[batch_start : batch_start + batch_size]
            if len(batch) < 2:
                continue

            # Determine mode
            if training_mode == "curriculum":
                mode = curriculum_phase(step, max_steps, phases)
            elif training_mode == "vanilla_static":
                mode = "static_hard"
            elif training_mode == "inbatch_only":
                mode = "inbatch"
            else:
                mode = training_mode

            questions = [r["question"] for r in batch]
            positives = [r["positive_text"] for r in batch]

            # Encode questions
            q_inputs = q_tokenizer(questions, padding=True, truncation=True, max_length=256, return_tensors="pt")
            q_inputs = {k: v.to(device) for k, v in q_inputs.items()}
            q_embs = q_model(**q_inputs).pooler_output
            q_embs = F.normalize(q_embs, p=2, dim=-1)

            # Encode positive passages
            p_inputs = c_tokenizer(positives, padding=True, truncation=True, max_length=256, return_tensors="pt")
            p_inputs = {k: v.to(device) for k, v in p_inputs.items()}
            p_embs = c_model(**p_inputs).pooler_output
            p_embs = F.normalize(p_embs, p=2, dim=-1)

            if mode in ("static_hard", "adversarial_hard"):
                # Add hard negatives
                neg_texts = []
                step_rng = random.Random(seed + step)
                for r in batch:
                    if r["hard_negative_texts"]:
                        neg_texts.append(step_rng.choice(r["hard_negative_texts"]))
                    else:
                        neg_texts.append(step_rng.choice(corpus_texts))

                n_inputs = c_tokenizer(neg_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
                n_inputs = {k: v.to(device) for k, v in n_inputs.items()}
                n_embs = c_model(**n_inputs).pooler_output
                n_embs = F.normalize(n_embs, p=2, dim=-1)

                candidates = torch.cat([p_embs, n_embs], dim=0)
            else:
                # In-batch negatives only
                candidates = p_embs

            logits = q_embs @ candidates.T / temperature
            labels = torch.arange(len(batch), device=device)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(q_model.parameters()) + list(c_model.parameters()),
                train_cfg["max_grad_norm"],
            )
            optimizer.step()

            losses.append(loss.item())
            step += 1

            if step % 50 == 0:
                avg_loss = np.mean(losses[-50:])
                logger.info(f"  Step {step}/{max_steps}, loss={avg_loss:.4f}, phase={mode}")

    q_model.eval()
    c_model.eval()
    avg_loss = np.mean(losses) if losses else 0.0
    logger.info(f"Training complete. Final avg loss: {avg_loss:.4f}")
    return q_model, c_model


# ──────────────────────────────────────────────────────────────────────
# Statistical Significance
# ──────────────────────────────────────────────────────────────────────

def paired_bootstrap_pvalue(a: list[float], b: list[float], trials: int = 1000, seed: int = 42) -> dict:
    if len(a) != len(b) or not a:
        return {"delta": 0.0, "p_value": 1.0}
    rng = random.Random(seed)
    n = len(a)
    observed = float(np.mean(a) - np.mean(b))
    extreme = 0
    for _ in range(trials):
        idx = [rng.randrange(n) for _ in range(n)]
        delta = float(np.mean([a[i] for i in idx]) - np.mean([b[i] for i in idx]))
        if abs(delta) >= abs(observed):
            extreme += 1
    return {"delta": observed, "p_value": (extreme + 1) / (trials + 1)}


# ──────────────────────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────────────────────

def generate_report(results: dict, output_path: Path) -> None:
    lines = ["# Adaptive DPR NQ Retriever - Experiment Report", ""]
    lines.append("## Summary")
    lines.append("Evaluation of BM25 baseline, pretrained DPR, curriculum-trained DPR,")
    lines.append("and in-batch-only ablation on Natural Questions retrieval.")
    lines.append("")

    for split in results.get("metadata", {}).get("splits", []):
        n_queries = results["metadata"].get(f"{split}_queries", "?")
        n_corpus = results["metadata"].get("corpus_size", "?")
        lines.append(f"## Split: {split} ({n_queries} queries, {n_corpus} passages)")
        lines.append("")
        lines.append("| Experiment | Recall@5 | Recall@20 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Lat (ms) | QPS | Index MB |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for name, exp in results.get("experiments", {}).items():
            m = exp.get("splits", {}).get(split)
            if not m:
                continue
            idx_mb = exp.get("systems", {}).get("index_memory_mb", 0.0)
            row = [
                f"`{name}`",
                f"{m.get('recall@5', 0):.4f}",
                f"{m.get('recall@20', 0):.4f}",
                f"{m.get('recall@100', 0):.4f}",
                f"{m.get('mrr@10', 0):.4f}",
                f"{m.get('qa_em', 0):.4f}",
                f"{m.get('qa_f1', 0):.4f}",
                f"{m.get('latency_p95_ms', 0):.2f}",
                f"{m.get('qps', 0):.1f}",
                f"{idx_mb:.2f}",
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    comp = results.get("comparisons", {}).get("proposed_vs_vanilla_recall20_dev")
    if comp:
        lines.append("## Statistical Comparison")
        lines.append(
            f"Proposed curriculum vs vanilla DPR on dev Recall@20: "
            f"delta={comp['delta']:.4f}, p-value={comp['p_value']:.4f}."
        )
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Report written to {output_path}")


# ──────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run adaptive DPR NQ experiment")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--skip-training", action="store_true", help="Skip fine-tuning, only eval pretrained")
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    if args.config:
        import yaml
        with open(args.config) as f:
            user_cfg = yaml.safe_load(f)
        # Deep merge
        for key in user_cfg:
            if isinstance(user_cfg[key], dict) and key in config:
                config[key].update(user_cfg[key])
            else:
                config[key] = user_cfg[key]

    # Setup
    seed = config["runtime"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_cuda = config["runtime"]["use_cuda"] and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    logger.info(f"Device: {device}")

    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(config["paths"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Prepare Data ──
    logger.info("=" * 60)
    logger.info("STEP 1: Preparing data")
    logger.info("=" * 60)

    processed_dir = Path(config["data"]["processed_dir"])
    if (processed_dir / "corpus.jsonl").exists():
        logger.info("Loading cached processed data...")
        data = {
            "corpus": _read_jsonl(processed_dir / "corpus.jsonl"),
            "train": _read_jsonl(processed_dir / "train.jsonl"),
            "dev": _read_jsonl(processed_dir / "dev.jsonl"),
            "test": _read_jsonl(processed_dir / "test.jsonl"),
        }
    else:
        data = prepare_data(config)

    corpus = data["corpus"]
    corpus_ids = [str(p["id"]) for p in corpus]
    corpus_texts = [f"{p.get('title', '')}. {p.get('text', '')}".strip(". ") for p in corpus]
    corpus_by_id = dict(zip(corpus_ids, corpus_texts))

    logger.info(f"Corpus: {len(corpus)} passages")
    logger.info(f"Train: {len(data['train'])} queries")
    logger.info(f"Dev: {len(data['dev'])} queries")
    logger.info(f"Test: {len(data['test'])} queries")

    eval_cfg = config["evaluation"]
    topk = eval_cfg["topk"]
    reader_topk = eval_cfg["reader_topk"]
    batch_size = eval_cfg["encode_batch_size"]

    results = {
        "metadata": {
            "device": str(device),
            "splits": ["dev", "test"],
            "topk": topk,
            "reader_topk": reader_topk,
            "corpus_size": len(corpus),
            "train_queries": len(data["train"]),
            "dev_queries": len(data["dev"]),
            "test_queries": len(data["test"]),
        },
        "experiments": {},
        "comparisons": {},
    }

    # ── Step 2: BM25 Baseline ──
    logger.info("=" * 60)
    logger.info("STEP 2: BM25 Baseline")
    logger.info("=" * 60)

    bm25 = BM25Retriever(corpus)
    bm25_result = {
        "kind": "bm25",
        "description": "BM25 lexical retrieval baseline",
        "splits": {},
        "systems": {"index_memory_mb": bm25.approx_bytes / (1024**2)},
    }
    for split in ["dev", "test"]:
        metrics = evaluate_retriever(bm25, data[split], corpus_by_id, topk, reader_topk, desc=f"BM25 {split}")
        bm25_result["splits"][split] = metrics
        logger.info(f"  BM25 {split}: Recall@20={metrics['recall@20']:.4f}, MRR@10={metrics['mrr@10']:.4f}")

    results["experiments"]["baseline_bm25"] = bm25_result
    del bm25
    gc.collect()

    # ── Step 3: Pretrained DPR ──
    logger.info("=" * 60)
    logger.info("STEP 3: Pretrained DPR Evaluation (baseline_vanilla_dpr)")
    logger.info("=" * 60)

    q_tok, q_model, c_tok, c_model = load_dpr_models(config, device)

    logger.info("Encoding corpus passages...")
    corpus_embs = encode_texts(c_tok, c_model, corpus_texts, batch_size, device, desc="Corpus")

    dense_retriever = DenseRetriever(corpus_embs, corpus_ids)

    vanilla_result = {
        "kind": "dense",
        "description": "Pretrained DPR (facebook/dpr-*-single-nq-base) without fine-tuning",
        "training_mode": "pretrained",
        "shared_encoder": False,
        "splits": {},
        "systems": {
            "index_memory_mb": dense_retriever.approx_bytes / (1024**2),
            "index_backend": "flat",
        },
    }

    for split in ["dev", "test"]:
        logger.info(f"Encoding {split} queries...")
        query_texts = [q["question"] for q in data[split]]
        query_embs = encode_texts(q_tok, q_model, query_texts, batch_size, device, desc=f"Q {split}")

        metrics = evaluate_retriever(
            dense_retriever, data[split], corpus_by_id, topk, reader_topk,
            query_embeddings=query_embs, desc=f"DPR {split}",
        )
        vanilla_result["splits"][split] = metrics
        logger.info(
            f"  DPR {split}: Recall@5={metrics['recall@5']:.4f}, "
            f"Recall@20={metrics['recall@20']:.4f}, MRR@10={metrics['mrr@10']:.4f}"
        )

    results["experiments"]["baseline_vanilla_dpr"] = vanilla_result

    # Save pretrained checkpoint (just the state dicts)
    torch.save({
        "q_model_state": q_model.state_dict(),
        "c_model_state": c_model.state_dict(),
        "experiment": "baseline_vanilla_dpr",
    }, ckpt_dir / "baseline_vanilla_dpr.pt")

    if not args.skip_training:
        # ── Step 4: Curriculum Training ──
        logger.info("=" * 60)
        logger.info("STEP 4: Curriculum Fine-tuning (proposed_curriculum)")
        logger.info("=" * 60)

        # Reload fresh pretrained models for fine-tuning
        _, q_model_ft, _, c_model_ft = load_dpr_models(config, device)

        q_model_ft, c_model_ft = train_curriculum(
            q_tok, q_model_ft, c_tok, c_model_ft,
            data["train"], corpus_by_id, config, device,
            training_mode="curriculum",
        )

        # Re-encode corpus with fine-tuned context encoder
        logger.info("Re-encoding corpus with fine-tuned model...")
        ft_corpus_embs = encode_texts(c_tok, c_model_ft, corpus_texts, batch_size, device, desc="FT Corpus")
        ft_retriever = DenseRetriever(ft_corpus_embs, corpus_ids)

        curriculum_result = {
            "kind": "dense",
            "description": "DPR fine-tuned with staged hard-negative curriculum",
            "training_mode": "curriculum",
            "shared_encoder": False,
            "splits": {},
            "systems": {
                "index_memory_mb": ft_retriever.approx_bytes / (1024**2),
                "index_backend": "flat",
            },
        }

        for split in ["dev", "test"]:
            query_texts = [q["question"] for q in data[split]]
            query_embs = encode_texts(q_tok, q_model_ft, query_texts, batch_size, device, desc=f"FT Q {split}")
            metrics = evaluate_retriever(
                ft_retriever, data[split], corpus_by_id, topk, reader_topk,
                query_embeddings=query_embs, desc=f"Curriculum {split}",
            )
            curriculum_result["splits"][split] = metrics
            logger.info(
                f"  Curriculum {split}: Recall@5={metrics['recall@5']:.4f}, "
                f"Recall@20={metrics['recall@20']:.4f}, MRR@10={metrics['mrr@10']:.4f}"
            )

        results["experiments"]["proposed_curriculum"] = curriculum_result

        torch.save({
            "q_model_state": q_model_ft.state_dict(),
            "c_model_state": c_model_ft.state_dict(),
            "experiment": "proposed_curriculum",
        }, ckpt_dir / "proposed_curriculum.pt")

        del q_model_ft, c_model_ft, ft_corpus_embs, ft_retriever
        gc.collect()
        torch.cuda.empty_cache() if use_cuda else None

        # ── Step 5: In-batch Only Ablation ──
        logger.info("=" * 60)
        logger.info("STEP 5: In-batch Only Ablation")
        logger.info("=" * 60)

        _, q_model_ib, _, c_model_ib = load_dpr_models(config, device)

        q_model_ib, c_model_ib = train_curriculum(
            q_tok, q_model_ib, c_tok, c_model_ib,
            data["train"], corpus_by_id, config, device,
            training_mode="inbatch_only",
        )

        logger.info("Re-encoding corpus with in-batch model...")
        ib_corpus_embs = encode_texts(c_tok, c_model_ib, corpus_texts, batch_size, device, desc="IB Corpus")
        ib_retriever = DenseRetriever(ib_corpus_embs, corpus_ids)

        inbatch_result = {
            "kind": "dense",
            "description": "DPR fine-tuned with in-batch negatives only (no hard negatives)",
            "training_mode": "inbatch_only",
            "shared_encoder": False,
            "splits": {},
            "systems": {
                "index_memory_mb": ib_retriever.approx_bytes / (1024**2),
                "index_backend": "flat",
            },
        }

        for split in ["dev", "test"]:
            query_texts = [q["question"] for q in data[split]]
            query_embs = encode_texts(q_tok, q_model_ib, query_texts, batch_size, device, desc=f"IB Q {split}")
            metrics = evaluate_retriever(
                ib_retriever, data[split], corpus_by_id, topk, reader_topk,
                query_embeddings=query_embs, desc=f"InBatch {split}",
            )
            inbatch_result["splits"][split] = metrics
            logger.info(
                f"  InBatch {split}: Recall@5={metrics['recall@5']:.4f}, "
                f"Recall@20={metrics['recall@20']:.4f}, MRR@10={metrics['mrr@10']:.4f}"
            )

        results["experiments"]["ablation_inbatch_only"] = inbatch_result

        torch.save({
            "q_model_state": q_model_ib.state_dict(),
            "c_model_state": c_model_ib.state_dict(),
            "experiment": "ablation_inbatch_only",
        }, ckpt_dir / "ablation_inbatch_only.pt")

        del q_model_ib, c_model_ib, ib_corpus_embs, ib_retriever
        gc.collect()
        torch.cuda.empty_cache() if use_cuda else None

    # ── Step 6: Statistical Comparison ──
    logger.info("=" * 60)
    logger.info("STEP 6: Statistical Comparison")
    logger.info("=" * 60)

    if "proposed_curriculum" in results["experiments"] and "baseline_vanilla_dpr" in results["experiments"]:
        a = results["experiments"]["proposed_curriculum"]["splits"]["dev"].get("per_query_recall20", [])
        b = results["experiments"]["baseline_vanilla_dpr"]["splits"]["dev"].get("per_query_recall20", [])
        comp = paired_bootstrap_pvalue(a, b, trials=config["evaluation"]["bootstrap_trials"], seed=seed)
        results["comparisons"]["proposed_vs_vanilla_recall20_dev"] = comp
        logger.info(f"  Curriculum vs Vanilla: delta={comp['delta']:.4f}, p={comp['p_value']:.4f}")

    # Clean up per-query arrays
    for exp in results["experiments"].values():
        for split_m in exp.get("splits", {}).values():
            split_m.pop("per_query_recall20", None)

    # ── Step 7: Save Results ──
    logger.info("=" * 60)
    logger.info("STEP 7: Saving results")
    logger.info("=" * 60)

    results_path = artifacts_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    report_path = artifacts_dir / "report.md"
    generate_report(results, report_path)

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    for name, exp in results["experiments"].items():
        dev_m = exp.get("splits", {}).get("dev", {})
        print(f"  {name:30s}  Recall@20={dev_m.get('recall@20', 0):.4f}  MRR@10={dev_m.get('mrr@10', 0):.4f}")
    print()


if __name__ == "__main__":
    main()
