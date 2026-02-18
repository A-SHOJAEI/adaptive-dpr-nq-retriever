from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from adaptive_dpr_nq_retriever.training.dataset import RetrievalTrainDataset, TrainRecord
from adaptive_dpr_nq_retriever.training.model import DualEncoderRetriever
from adaptive_dpr_nq_retriever.utils.io import write_json
from adaptive_dpr_nq_retriever.utils.repro import set_reproducibility


def _select_mode(experiment_mode: str, step: int, total_steps: int, curriculum: dict[str, Any]) -> str:
    if experiment_mode != "curriculum":
        return experiment_mode

    phases = curriculum.get(
        "phases",
        [
            {"name": "inbatch", "fraction": 0.34},
            {"name": "static_hard", "fraction": 0.33},
            {"name": "adversarial_hard", "fraction": 0.33},
        ],
    )

    boundaries: list[tuple[str, int]] = []
    consumed = 0
    for i, phase in enumerate(phases):
        fraction = float(phase.get("fraction", 0.0))
        if i == len(phases) - 1:
            length = total_steps - consumed
        else:
            length = max(1, int(round(total_steps * fraction)))
        consumed += length
        boundaries.append((str(phase["name"]), consumed))

    for name, upper in boundaries:
        if step < upper:
            return name
    return str(phases[-1]["name"])


def _pick_negative_text(record: TrainRecord, mode: str, rng: random.Random, corpus_texts: list[str]) -> str:
    if mode == "adversarial_hard":
        if record.adv_negative_texts:
            return rng.choice(record.adv_negative_texts)
        if record.hard_negative_texts:
            return rng.choice(record.hard_negative_texts)
    if mode == "static_hard":
        if record.hard_negative_texts:
            return rng.choice(record.hard_negative_texts)
    # fallback: random corpus text
    return rng.choice(corpus_texts)


def _compute_loss(
    model: DualEncoderRetriever,
    batch: list[TrainRecord],
    mode: str,
    temperature: float,
    device: torch.device,
    rng: random.Random,
    corpus_texts: list[str],
) -> torch.Tensor:
    query_texts = [r.question for r in batch]
    pos_texts = [r.positive_text for r in batch]

    q_emb = model.encode_queries(query_texts, device=device)
    p_emb = model.encode_passages(pos_texts, device=device)

    if mode in {"static_hard", "adversarial_hard"}:
        neg_texts = [_pick_negative_text(r, mode, rng, corpus_texts) for r in batch]
        neg_emb = model.encode_passages(neg_texts, device=device)
        candidates = torch.cat([p_emb, neg_emb], dim=0)
    elif mode == "inbatch":
        candidates = p_emb
    else:
        raise ValueError(f"Unsupported training mode: {mode}")

    logits = q_emb @ candidates.transpose(0, 1)
    logits = logits / temperature
    labels = torch.arange(len(batch), dtype=torch.long, device=device)
    return F.cross_entropy(logits, labels)


def train_experiments(config: dict[str, Any], data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    runtime_cfg = config.get("runtime", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    experiments = config.get("experiments", {})

    seed = int(runtime_cfg.get("seed", 13))
    set_reproducibility(
        seed=seed,
        deterministic=bool(runtime_cfg.get("deterministic", True)),
        cudnn_benchmark=bool(runtime_cfg.get("cudnn_benchmark", False)),
    )

    use_cuda = bool(runtime_cfg.get("use_cuda", True)) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    dataset = RetrievalTrainDataset(data["train"], data["corpus"])
    if len(dataset) == 0:
        raise RuntimeError("No usable training records found in processed train split")

    corpus_texts = [
        f"{row.get('title', '').strip()}. {row.get('text', '').strip()}".strip(" .")
        for row in data["corpus"]
    ]
    if not corpus_texts:
        raise RuntimeError("Processed corpus is empty")

    batch_size = int(train_cfg.get("batch_size", 8))
    max_steps = int(train_cfg.get("max_steps", 100))
    lr = float(train_cfg.get("learning_rate", 2e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    grad_clip = float(train_cfg.get("max_grad_norm", 1.0))
    temperature = float(train_cfg.get("temperature", 0.05))

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        collate_fn=lambda x: x,
        generator=loader_generator,
    )

    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    ckpt_dir = Path(config["paths"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "device": str(device),
        "seed": seed,
        "experiments": {},
    }

    for exp_idx, (exp_name, exp_cfg) in enumerate(experiments.items()):
        if exp_cfg.get("kind") != "dense":
            continue

        experiment_mode = str(exp_cfg["training_mode"])
        if experiment_mode == "inbatch_only":
            mode_alias = "inbatch"
        elif experiment_mode == "vanilla_static":
            mode_alias = "static_hard"
        else:
            mode_alias = experiment_mode

        shared = bool(exp_cfg.get("shared_encoder", False))
        experiment_seed = seed + exp_idx
        set_reproducibility(
            seed=experiment_seed,
            deterministic=bool(runtime_cfg.get("deterministic", True)),
            cudnn_benchmark=bool(runtime_cfg.get("cudnn_benchmark", False)),
        )

        model = DualEncoderRetriever(encoder_cfg=model_cfg.get("encoder", {}), shared_encoder=shared)
        model.to(device)
        model.train()

        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        losses: list[float] = []
        step = 0
        started = time.time()

        while step < max_steps:
            for batch in dataloader:
                if step >= max_steps:
                    break

                mode = _select_mode(mode_alias, step=step, total_steps=max_steps, curriculum=train_cfg.get("curriculum", {}))
                optimizer.zero_grad(set_to_none=True)

                loss = _compute_loss(
                    model=model,
                    batch=batch,
                    mode=mode,
                    temperature=temperature,
                    device=device,
                    rng=random.Random(experiment_seed + step),
                    corpus_texts=corpus_texts,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

                losses.append(float(loss.detach().cpu().item()))
                step += 1

        elapsed_s = time.time() - started
        avg_loss = float(sum(losses) / max(1, len(losses)))

        ckpt_path = ckpt_dir / f"{exp_name}.pt"
        torch.save(
            {
                "experiment_name": exp_name,
                "experiment_config": exp_cfg,
                "model_config": model_cfg,
                "training_config": train_cfg,
                "state_dict": model.state_dict(),
                "shared_encoder": shared,
            },
            ckpt_path,
        )

        summary["experiments"][exp_name] = {
            "kind": "dense",
            "training_mode": experiment_mode,
            "shared_encoder": shared,
            "checkpoint": str(ckpt_path),
            "steps": max_steps,
            "avg_loss": avg_loss,
            "seconds": elapsed_s,
            "steps_per_second": max_steps / max(elapsed_s, 1e-8),
        }

    write_json(artifacts_dir / "train_summary.json", summary)
    return summary
