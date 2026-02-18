from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adaptive_dpr_nq_retriever.evaluation.indexes import BM25Retriever, DenseRetriever
from adaptive_dpr_nq_retriever.evaluation.metrics import best_em_f1, paired_bootstrap_pvalue, retrieval_metrics
from adaptive_dpr_nq_retriever.training.model import DualEncoderRetriever
from adaptive_dpr_nq_retriever.utils.io import write_json
from adaptive_dpr_nq_retriever.utils.repro import set_reproducibility

_CAPITALIZED_SPAN = re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})")
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def _build_passage_text(row: dict[str, Any]) -> str:
    title = str(row.get("title", "")).strip()
    text = str(row.get("text", "")).strip()
    if title and text:
        return f"{title}. {text}"
    return text or title


def _fixed_reader(question: str, passages: list[str]) -> str:
    q = question.lower().strip()
    if not passages:
        return ""

    for p in passages:
        if "when" in q:
            year = _YEAR.search(p)
            if year:
                return year.group(1)

        if "who" in q:
            match = _CAPITALIZED_SPAN.search(p)
            if match:
                return match.group(1)

        if "where" in q:
            match = _CAPITALIZED_SPAN.search(p)
            if match:
                return match.group(1)

    # fallback: first short sentence-like span
    first = passages[0].split(".")[0]
    tokens = first.split()
    return " ".join(tokens[:8]).strip()


def _encode_texts(
    model: DualEncoderRetriever,
    texts: list[str],
    batch_size: int,
    device: torch.device,
    query: bool,
) -> np.ndarray:
    out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            if query:
                emb = model.encode_queries(batch, device=device)
            else:
                emb = model.encode_passages(batch, device=device)
            out.append(emb.detach().cpu().numpy())
    if not out:
        return np.zeros((0, model.output_dim), dtype=np.float32)
    return np.concatenate(out, axis=0).astype(np.float32, copy=False)


def _evaluate_retriever(
    retriever: Any,
    split_rows: list[dict[str, Any]],
    corpus_by_id: dict[str, str],
    topk: int,
    reader_topk: int,
    query_embeddings: np.ndarray | None = None,
) -> dict[str, Any]:
    ranked_ids: list[list[str]] = []
    positives: list[set[str]] = []
    latencies_ms: list[float] = []
    em_scores: list[float] = []
    f1_scores: list[float] = []

    for i, row in enumerate(split_rows):
        if query_embeddings is not None:
            result = retriever.search(query_embeddings[i], topk=topk)
        else:
            result = retriever.search(str(row.get("question", "")), topk=topk)

        ranked_ids.append(result.ranked_ids)
        positives.append(set(str(x) for x in row.get("positive_passage_ids", [])))
        latencies_ms.append(float(result.latency_ms))

        passages = [corpus_by_id[pid] for pid in result.ranked_ids[:reader_topk] if pid in corpus_by_id]
        prediction = _fixed_reader(str(row.get("question", "")), passages)
        em, f1 = best_em_f1(prediction, row.get("answers", []))
        em_scores.append(em)
        f1_scores.append(f1)

    ret = retrieval_metrics(ranked_ids, positives)
    ret["latency_p95_ms"] = float(np.percentile(latencies_ms, 95) if latencies_ms else 0.0)
    ret["latency_avg_ms"] = float(np.mean(latencies_ms) if latencies_ms else 0.0)
    ret["qps"] = float(1000.0 / max(ret["latency_avg_ms"], 1e-8))
    ret["qa_em"] = float(np.mean(em_scores) if em_scores else 0.0)
    ret["qa_f1"] = float(np.mean(f1_scores) if f1_scores else 0.0)
    ret["per_query_recall20"] = [
        1.0 if any(pid in gold for pid in pred[:20]) else 0.0
        for pred, gold in zip(ranked_ids, positives)
        if gold
    ]
    return ret


def evaluate_experiments(config: dict[str, Any], data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    runtime_cfg = config.get("runtime", {})
    eval_cfg = config.get("evaluation", {})
    experiments_cfg = config.get("experiments", {})

    set_reproducibility(
        seed=int(runtime_cfg.get("seed", 13)),
        deterministic=bool(runtime_cfg.get("deterministic", True)),
        cudnn_benchmark=bool(runtime_cfg.get("cudnn_benchmark", False)),
    )

    topk = int(eval_cfg.get("topk", 100))
    reader_topk = int(eval_cfg.get("reader_topk", 20))
    encode_batch_size = int(eval_cfg.get("encode_batch_size", 64))
    splits = [s for s in eval_cfg.get("splits", ["dev"]) if s in data]
    recall20_target = float(eval_cfg.get("recall20_target", 0.0))

    use_cuda = bool(runtime_cfg.get("use_cuda", True)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    corpus_ids = [str(r["id"]) for r in data["corpus"]]
    corpus_texts = [_build_passage_text(r) for r in data["corpus"]]
    corpus_by_id = dict(zip(corpus_ids, corpus_texts))

    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    indexes_dir = Path(config["paths"]["indexes_dir"])
    indexes_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "metadata": {
            "device": str(device),
            "splits": splits,
            "topk": topk,
            "reader_topk": reader_topk,
            "recall20_target": recall20_target,
        },
        "experiments": {},
        "comparisons": {},
    }

    # Baseline: BM25 lexical retrieval.
    if "baseline_bm25" in experiments_cfg:
        bm25 = BM25Retriever(data["corpus"])
        bm25_result = {
            "kind": "bm25",
            "description": experiments_cfg["baseline_bm25"].get("description", ""),
            "splits": {},
            "systems": {
                "index_memory_mb": bm25.approx_index_bytes / (1024**2),
            },
        }
        for split in splits:
            metrics = _evaluate_retriever(
                retriever=bm25,
                split_rows=data[split],
                corpus_by_id=corpus_by_id,
                topk=topk,
                reader_topk=reader_topk,
                query_embeddings=None,
            )
            recall20 = float(metrics.get("recall@20", 0.0))
            metrics["qps_at_recall20_target"] = float(metrics["qps"] if recall20 >= recall20_target else 0.0)
            bm25_result["splits"][split] = metrics

        results["experiments"]["baseline_bm25"] = bm25_result

    # Dense experiments: vanilla DPR baseline + proposed + ablation.
    for exp_name, exp_cfg in experiments_cfg.items():
        if exp_cfg.get("kind") != "dense":
            continue

        ckpt_path = Path(config["paths"]["checkpoints_dir"]) / f"{exp_name}.pt"
        if not ckpt_path.exists():
            continue

        state = torch.load(ckpt_path, map_location="cpu")
        model_cfg = state.get("model_config", config.get("model", {}))
        shared = bool(state.get("shared_encoder", exp_cfg.get("shared_encoder", False)))

        model = DualEncoderRetriever(encoder_cfg=model_cfg.get("encoder", {}), shared_encoder=shared)
        model.load_state_dict(state["state_dict"], strict=True)
        model.to(device)
        model.eval()

        corpus_embeddings = _encode_texts(
            model=model,
            texts=corpus_texts,
            batch_size=encode_batch_size,
            device=device,
            query=False,
        )

        index_backend = exp_cfg.get("index_backend", eval_cfg.get("dense_index", {"backend": "flat"}))
        dense = DenseRetriever(corpus_embeddings, corpus_ids, index_cfg=index_backend)

        np.save(indexes_dir / f"{exp_name}_corpus_embeddings.npy", corpus_embeddings)
        with (indexes_dir / f"{exp_name}_corpus_ids.json").open("w", encoding="utf-8") as f:
            json.dump(corpus_ids, f)

        exp_result: dict[str, Any] = {
            "kind": "dense",
            "description": exp_cfg.get("description", ""),
            "training_mode": exp_cfg.get("training_mode"),
            "shared_encoder": bool(exp_cfg.get("shared_encoder", False)),
            "splits": {},
            "systems": {
                "index_memory_mb": dense.approx_index_bytes / (1024**2),
                "index_backend": dense.backend,
            },
        }

        for split in splits:
            split_rows = data[split]
            query_embeddings = _encode_texts(
                model=model,
                texts=[str(r.get("question", "")) for r in split_rows],
                batch_size=encode_batch_size,
                device=device,
                query=True,
            )
            metrics = _evaluate_retriever(
                retriever=dense,
                split_rows=split_rows,
                corpus_by_id=corpus_by_id,
                topk=topk,
                reader_topk=reader_topk,
                query_embeddings=query_embeddings,
            )
            recall20 = float(metrics.get("recall@20", 0.0))
            metrics["qps_at_recall20_target"] = float(metrics["qps"] if recall20 >= recall20_target else 0.0)
            exp_result["splits"][split] = metrics

        results["experiments"][exp_name] = exp_result

    # Paired bootstrap significance for Recall@20 on dev split.
    proposed_key = "proposed_curriculum"
    vanilla_key = "baseline_vanilla_dpr"
    split = "dev"
    if (
        proposed_key in results["experiments"]
        and vanilla_key in results["experiments"]
        and split in results["experiments"][proposed_key]["splits"]
        and split in results["experiments"][vanilla_key]["splits"]
    ):
        a = results["experiments"][proposed_key]["splits"][split].get("per_query_recall20", [])
        b = results["experiments"][vanilla_key]["splits"][split].get("per_query_recall20", [])
        results["comparisons"]["proposed_vs_vanilla_recall20_dev"] = paired_bootstrap_pvalue(
            a=a,
            b=b,
            trials=int(eval_cfg.get("bootstrap_trials", 1000)),
            seed=int(runtime_cfg.get("seed", 13)),
        )

    # Remove per-query arrays from top-level artifact for cleaner machine readability.
    for exp in results["experiments"].values():
        for split_metrics in exp.get("splits", {}).values():
            split_metrics.pop("per_query_recall20", None)

    write_json(artifacts_dir / "results.json", results)
    return results
