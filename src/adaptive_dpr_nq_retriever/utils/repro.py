from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_reproducibility(seed: int, deterministic: bool = True, cudnn_benchmark: bool = False) -> None:
    """Set random seeds and deterministic flags for reproducible training/eval."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Required by CUDA >= 10.2 for deterministic GEMM paths.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark if not deterministic else False

    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
    except Exception:
        # Older torch versions may not support this fully.
        pass
