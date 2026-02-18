from __future__ import annotations

from pathlib import Path
from typing import Any

from adaptive_dpr_nq_retriever.utils.io import read_json


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def generate_report(results: dict[str, Any], output_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Adaptive DPR NQ Retriever Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("This run evaluates BM25 baseline, vanilla DPR dense baseline, proposed curriculum training, and the in-batch-only ablation.")
    lines.append("")

    for split in results.get("metadata", {}).get("splits", []):
        lines.append(f"## Split: {split}")
        lines.append("")
        lines.append("| Experiment | Recall@20 | Recall@50 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Latency (ms) | QPS | Index MB |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for exp_name, exp in results.get("experiments", {}).items():
            split_metrics = exp.get("splits", {}).get(split)
            if not split_metrics:
                continue
            index_mb = exp.get("systems", {}).get("index_memory_mb", 0.0)
            row = [
                exp_name,
                _fmt(split_metrics.get("recall@20", 0.0)),
                _fmt(split_metrics.get("recall@50", 0.0)),
                _fmt(split_metrics.get("recall@100", 0.0)),
                _fmt(split_metrics.get("mrr@10", 0.0)),
                _fmt(split_metrics.get("qa_em", 0.0)),
                _fmt(split_metrics.get("qa_f1", 0.0)),
                _fmt(split_metrics.get("latency_p95_ms", 0.0)),
                _fmt(split_metrics.get("qps", 0.0)),
                _fmt(index_mb),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines.append("## Statistical Comparison")
    comparison = results.get("comparisons", {}).get("proposed_vs_vanilla_recall20_dev")
    if comparison:
        lines.append(
            "Proposed curriculum vs vanilla DPR on dev Recall@20: "
            f"delta={_fmt(comparison.get('delta', 0.0))}, p-value={_fmt(comparison.get('p_value', 1.0))}."
        )
    else:
        lines.append("No paired bootstrap comparison was available for this run.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_report_from_results(results_path: Path, output_path: Path) -> None:
    results = read_json(results_path)
    generate_report(results, output_path)
