from __future__ import annotations

import argparse
from pathlib import Path

from adaptive_dpr_nq_retriever.config import ensure_dirs, load_config
from adaptive_dpr_nq_retriever.data.prepare import load_processed, prepare_data
from adaptive_dpr_nq_retriever.evaluation.evaluate import evaluate_experiments
from adaptive_dpr_nq_retriever.report import generate_report, generate_report_from_results
from adaptive_dpr_nq_retriever.training.train import train_experiments


def _ensure_processed_exists(config: dict) -> None:
    processed_dir = Path(config["paths"]["processed_data_dir"])
    needed = [processed_dir / "corpus.jsonl", processed_dir / "train.jsonl", processed_dir / "dev.jsonl", processed_dir / "test.jsonl"]
    if not all(p.exists() for p in needed):
        prepare_data(config)


def run_data(config_path: str) -> None:
    config = load_config(config_path)
    ensure_dirs(config)
    prepare_data(config)


def run_train(config_path: str) -> None:
    config = load_config(config_path)
    ensure_dirs(config)
    _ensure_processed_exists(config)
    data = load_processed(config)
    train_experiments(config, data)


def run_eval(config_path: str) -> None:
    config = load_config(config_path)
    ensure_dirs(config)
    _ensure_processed_exists(config)
    data = load_processed(config)
    results = evaluate_experiments(config, data)

    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    generate_report(results, artifacts_dir / "report.md")


def run_report(config_path: str) -> None:
    config = load_config(config_path)
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    generate_report_from_results(artifacts_dir / "results.json", artifacts_dir / "report.md")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive DPR NQ Retriever pipeline")
    parser.add_argument("command", choices=["data", "train", "eval", "report"])
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "data":
        run_data(args.config)
    elif args.command == "train":
        run_train(args.config)
    elif args.command == "eval":
        run_eval(args.config)
    elif args.command == "report":
        run_report(args.config)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
