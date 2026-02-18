# Adaptive DPR NQ Retriever - Experiment Report

## Summary
Evaluation of BM25 baseline, pretrained DPR, curriculum-trained DPR,
and in-batch-only ablation on Natural Questions retrieval.

## Split: dev (500 queries, 29537 passages)

| Experiment | Recall@5 | Recall@20 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Lat (ms) | QPS | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_bm25` | 0.7400 | 0.8680 | 0.9240 | 0.5683 | 0.0340 | 0.0746 | 146.70 | 9.7 | 17.71 |
| `baseline_vanilla_dpr` | 0.9500 | 0.9780 | 0.9920 | 0.8556 | 0.0780 | 0.1396 | 2.86 | 455.5 | 86.53 |
| `proposed_curriculum` | 0.9440 | 0.9760 | 0.9900 | 0.8656 | 0.0880 | 0.1541 | 2.86 | 476.3 | 86.53 |
| `ablation_inbatch_only` | 0.9520 | 0.9760 | 0.9900 | 0.8759 | 0.0920 | 0.1551 | 4.61 | 374.3 | 86.53 |

## Split: test (500 queries, 29537 passages)

| Experiment | Recall@5 | Recall@20 | Recall@100 | MRR@10 | QA EM | QA F1 | P95 Lat (ms) | QPS | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_bm25` | 0.7360 | 0.8700 | 0.9240 | 0.5731 | 0.0340 | 0.0609 | 153.92 | 9.7 | 17.71 |
| `baseline_vanilla_dpr` | 0.9520 | 0.9800 | 0.9900 | 0.8527 | 0.0960 | 0.1551 | 2.84 | 476.2 | 86.53 |
| `proposed_curriculum` | 0.9480 | 0.9740 | 0.9900 | 0.8719 | 0.1100 | 0.1756 | 2.71 | 516.4 | 86.53 |
| `ablation_inbatch_only` | 0.9600 | 0.9800 | 0.9880 | 0.8820 | 0.0960 | 0.1565 | 3.45 | 411.5 | 86.53 |

## Statistical Comparison
Proposed curriculum vs vanilla DPR on dev Recall@20: delta=-0.0020, p-value=0.8651.

