"""Helpers that make runs repeatable."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_random_seed(random_seed: int) -> None:
    """Fix the random seed for Python, NumPy and (if installed) PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(random_seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
