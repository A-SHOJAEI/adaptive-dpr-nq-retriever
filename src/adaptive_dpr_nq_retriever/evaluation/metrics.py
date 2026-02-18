from __future__ import annotations

import collections
import random
import re
import string
from typing import Iterable

import numpy as np


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def best_em_f1(prediction: str, answers: Iterable[str]) -> tuple[float, float]:
    answers_list = [a for a in answers if a]
    if not answers_list:
        return 0.0, 0.0
    em = max(exact_match(prediction, a) for a in answers_list)
    f1 = max(token_f1(prediction, a) for a in answers_list)
    return em, f1


def retrieval_metrics(ranked_ids: list[list[str]], positives: list[set[str]]) -> dict[str, float]:
    ks = [20, 50, 100]
    recalls = {k: [] for k in ks}
    mrr10: list[float] = []

    for pred_ids, gold in zip(ranked_ids, positives):
        if not gold:
            continue
        for k in ks:
            topk = pred_ids[:k]
            hit = any(pid in gold for pid in topk)
            recalls[k].append(1.0 if hit else 0.0)

        reciprocal = 0.0
        for idx, pid in enumerate(pred_ids[:10], start=1):
            if pid in gold:
                reciprocal = 1.0 / idx
                break
        mrr10.append(reciprocal)

    output = {f"recall@{k}": float(np.mean(vals) if vals else 0.0) for k, vals in recalls.items()}
    output["mrr@10"] = float(np.mean(mrr10) if mrr10 else 0.0)
    output["eligible_queries"] = int(len(mrr10))
    return output


def paired_bootstrap_pvalue(
    a: list[float],
    b: list[float],
    trials: int = 1000,
    seed: int = 13,
) -> dict[str, float]:
    if len(a) != len(b) or not a:
        return {"delta": 0.0, "p_value": 1.0}

    rng = random.Random(seed)
    n = len(a)
    observed = float(np.mean(a) - np.mean(b))

    more_extreme = 0
    for _ in range(trials):
        indices = [rng.randrange(0, n) for _ in range(n)]
        sample_a = [a[i] for i in indices]
        sample_b = [b[i] for i in indices]
        delta = float(np.mean(sample_a) - np.mean(sample_b))
        if abs(delta) >= abs(observed):
            more_extreme += 1

    p_value = (more_extreme + 1) / (trials + 1)
    return {"delta": observed, "p_value": float(p_value)}
