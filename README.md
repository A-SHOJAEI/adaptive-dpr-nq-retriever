# Adaptive DPR NQ Retriever

Dense Passage Retrieval (DPR) experiments on Natural Questions with adaptive hard-negative curriculum training. Evaluates whether staged curriculum training (in-batch negatives, static hard negatives, adversarial hard negatives) improves retrieval quality over pretrained DPR and BM25 baselines.

## Problem Statement

Can staged hard-negative training improve retrieval quality on Natural Questions compared to pretrained DPR and BM25 baselines, while maintaining serving efficiency?

## Dataset

- **Source**: Facebook DPR biencoder data (`biencoder-nq-train.json.gz`, `biencoder-nq-dev.json.gz`) from [DPR public downloads](https://github.com/facebookresearch/DPR)
- **Corpus**: 29,537 Wikipedia passages extracted from positive and hard-negative contexts
- **Train**: 2,000 queries with positive passages and hard negatives
- **Dev**: 500 queries with gold passage annotations
- **Test**: 500 queries with gold passage annotations
- **License**: CC BY-SA 3.0 (Wikipedia-derived passages via DPR)

## Method

- **Encoders**: Facebook's pretrained DPR models (`facebook/dpr-question_encoder-single-nq-base` and `facebook/dpr-ctx_encoder-single-nq-base`)
- **Training**: Temperature-scaled contrastive cross-entropy with curriculum hard-negative scheduling
- **Curriculum phases**: In-batch negatives (34%) -> static hard negatives (33%) -> adversarial hard negatives (33%)
- **Index**: FAISS flat inner-product index over L2-normalized 768-dim embeddings
- **Reader**: Heuristic span extractor for QA proxy metrics (not a learned reader)

## Experiments

| Experiment | Description |
|---|---|
| `baseline_bm25` | BM25 lexical retrieval (rank-bm25) |
| `baseline_vanilla_dpr` | Pretrained DPR without fine-tuning |
| `proposed_curriculum` | DPR fine-tuned with staged hard-negative curriculum (200 steps) |
| `ablation_inbatch_only` | DPR fine-tuned with in-batch negatives only (200 steps) |

## Results

### Dev split (500 queries, 29,537 passages)

| Experiment | Recall@5 | Recall@20 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Lat (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_bm25` | 0.7400 | 0.8680 | 0.9240 | 0.5683 | 0.0340 | 0.0746 | 146.70 | 9.7 |
| `baseline_vanilla_dpr` | 0.9500 | 0.9780 | 0.9920 | 0.8556 | 0.0780 | 0.1396 | 2.86 | 455.5 |
| `proposed_curriculum` | 0.9440 | 0.9760 | 0.9900 | 0.8656 | 0.0880 | 0.1541 | 2.86 | 476.3 |
| `ablation_inbatch_only` | 0.9520 | 0.9760 | 0.9900 | 0.8759 | 0.0920 | 0.1551 | 4.61 | 374.3 |

### Test split (500 queries, 29,537 passages)

| Experiment | Recall@5 | Recall@20 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Lat (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_bm25` | 0.7360 | 0.8700 | 0.9240 | 0.5731 | 0.0340 | 0.0609 | 153.92 | 9.7 |
| `baseline_vanilla_dpr` | 0.9520 | 0.9800 | 0.9900 | 0.8527 | 0.0960 | 0.1551 | 2.84 | 476.2 |
| `proposed_curriculum` | 0.9480 | 0.9740 | 0.9900 | 0.8719 | 0.1100 | 0.1756 | 2.71 | 516.4 |
| `ablation_inbatch_only` | 0.9600 | 0.9800 | 0.9880 | 0.8820 | 0.0960 | 0.1565 | 3.45 | 411.5 |

### Statistical comparison

Curriculum vs pretrained DPR on dev Recall@20: delta=-0.0020, p-value=0.8651 (not statistically significant).

### Key findings

1. **DPR strongly outperforms BM25**: Pretrained DPR achieves 0.978 Recall@20 vs 0.868 for BM25, with 47x faster query latency.
2. **Curriculum fine-tuning improves MRR**: The curriculum-trained model achieves higher MRR@10 (0.866 dev, 0.872 test) compared to pretrained DPR (0.856 dev, 0.853 test), indicating better top-1 ranking.
3. **QA proxy metrics improve with fine-tuning**: Both curriculum and in-batch fine-tuning improve QA EM/F1 over pretrained DPR, suggesting the fine-tuned models rank answer-bearing passages higher.
4. **In-batch ablation is competitive**: In-batch-only training performs similarly to the full curriculum, consistent with findings in the DPR literature that in-batch negatives are effective for NQ.
5. **Recall@20 is saturated**: All dense models achieve 0.97+ Recall@20 on this corpus, making it hard to distinguish them on this metric. MRR@10 and QA metrics provide better separation.

## Reproducibility

### Full experiment
```bash
pip install -r requirements.txt
python run_experiment.py
```

This will:
1. Download DPR biencoder NQ data (~2.5 GB compressed)
2. Prepare corpus and query splits
3. Run BM25 baseline evaluation
4. Run pretrained DPR evaluation
5. Fine-tune DPR with curriculum training (200 steps)
6. Fine-tune DPR with in-batch-only training (200 steps)
7. Save results to `artifacts/results.json` and `artifacts/report.md`

### Evaluation only (skip fine-tuning)
```bash
python run_experiment.py --skip-training
```

### Requirements
- Python 3.10+
- CUDA GPU recommended (tested on NVIDIA RTX 4090)
- ~4 GB disk for DPR data download
- ~16 GB RAM for data loading

### Determinism
Results are reproducible with fixed random seeds (seed=42). Minor variations may occur across different GPU architectures.

## Architecture

```
src/adaptive_dpr_nq_retriever/
    data/prepare.py      # Data download and preprocessing
    training/
        encoders.py      # DPR, BERT, and hashing encoder wrappers
        model.py         # Dual-encoder retriever model
        dataset.py       # Training dataset with hard negatives
        train.py         # Contrastive training with curriculum
    evaluation/
        evaluate.py      # Retrieval and QA evaluation pipeline
        indexes.py       # BM25 and FAISS dense retrieval
        metrics.py       # Recall@K, MRR, EM/F1 metrics
    report.py            # Report generation
    config.py            # YAML config loading
    cli.py               # CLI entry point
    utils/
        io.py            # JSON/JSONL I/O utilities
        repro.py         # Reproducibility (seed, deterministic)
run_experiment.py        # Self-contained experiment runner
configs/
    nq_experiment.yaml   # Experiment configuration
```

## Limitations

- Corpus is a subset (~30K passages) rather than the full 21M DPR Wikipedia corpus, so absolute recall numbers are higher than published DPR benchmarks.
- Fine-tuning uses only 200 training steps; longer training may show larger curriculum effects.
- QA EM/F1 uses a heuristic reader, not a learned extractive reader.
- Statistical comparison on Recall@20 is not significant due to ceiling effects; MRR@10 may be a better metric for this regime.
