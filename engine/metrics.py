"""분류 지표: per-class F1, macro-F1, recall, paired bootstrap."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def per_class_f1(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict[str, float]:
    out = {}
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        out[c] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> float:
    return float(np.mean(list(per_class_f1(y_true, y_pred, classes).values())))


def per_class_recall(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict[str, float | None]:
    out = {}
    for c in classes:
        idx = [i for i, t in enumerate(y_true) if t == c]
        out[c] = None if not idx else sum(y_pred[i] == c for i in idx) / len(idx)
    return out


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(np.mean([t == p for t, p in zip(y_true, y_pred)]))


def paired_bootstrap(metric: Callable[[list[int]], float], n: int, reps: int = 2000, seed: int = 42) -> dict:
    """metric(idx) 를 case-level 재표집으로 반복. 같은 idx 를 두 설정에 쓰면 paired 차이가 된다."""
    rng = np.random.default_rng(seed)
    vals = [metric(list(rng.integers(0, n, n))) for _ in range(reps)]
    return {"mean": float(np.mean(vals)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
