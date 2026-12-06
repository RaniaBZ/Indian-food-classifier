"""Evaluation metrics in plain Python, so they can be unit-tested without a GPU or numpy."""
from __future__ import annotations

import math
import random
from collections import defaultdict


def argmax(row: list[float]) -> int:
    return max(range(len(row)), key=row.__getitem__)


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def top_k_accuracy(y_true: list[int], probs: list[list[float]], k: int = 3) -> float:
    hits = 0
    for t, row in zip(y_true, probs):
        top = sorted(range(len(row)), key=row.__getitem__, reverse=True)[:k]
        hits += t in top
    return hits / len(y_true)


def confusion_matrix(y_true: list[int], y_pred: list[int], n_classes: int) -> list[list[int]]:
    m = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        m[t][p] += 1
    return m


def per_class_report(y_true: list[int], y_pred: list[int], names: list[str]) -> dict[str, dict]:
    cm = confusion_matrix(y_true, y_pred, len(names))
    out = {}
    for i, name in enumerate(names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(len(names))) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {"precision": prec, "recall": rec, "f1": f1, "support": sum(cm[i])}
    return out


def macro_f1(report: dict[str, dict]) -> float:
    return sum(v["f1"] for v in report.values()) / len(report)


def expected_calibration_error(
    y_true: list[int], probs: list[list[float]], n_bins: int = 10
) -> float:
    """Gap between confidence and accuracy, averaged over confidence bins.

    0 means "when the model says 90% it is right 90% of the time".
    """
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for t, row in zip(y_true, probs):
        p = argmax(row)
        conf = row[p]
        b = min(int(conf * n_bins), n_bins - 1)
        bins[b].append((conf, p == t))
    n = len(y_true)
    ece = 0.0
    for items in bins.values():
        avg_conf = sum(c for c, _ in items) / len(items)
        acc = sum(ok for _, ok in items) / len(items)
        ece += len(items) / n * abs(avg_conf - acc)
    return ece


def worst_misses(
    y_true: list[int], probs: list[list[float]], names: list[str], n: int = 20
) -> list[dict]:
    """Wrong predictions the model was most confident about (the most informative errors)."""
    misses = []
    for idx, (t, row) in enumerate(zip(y_true, probs)):
        p = argmax(row)
        if p != t:
            misses.append(
                {"index": idx, "true": names[t], "pred": names[p], "confidence": row[p]}
            )
    misses.sort(key=lambda m: m["confidence"], reverse=True)
    return misses[:n]


def most_confused_pairs(cm: list[list[int]], names: list[str], n: int = 5) -> list[dict]:
    pairs = [
        {"true": names[i], "pred": names[j], "count": cm[i][j]}
        for i in range(len(cm))
        for j in range(len(cm))
        if i != j and cm[i][j]
    ]
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:n]


def coverage_at_threshold(
    y_true: list[int], probs: list[list[float]], threshold: float
) -> dict[str, float]:
    """Answer only when confident: share of images answered, and accuracy on those."""
    kept = [(t, row) for t, row in zip(y_true, probs) if max(row) >= threshold]
    if not kept:
        return {"threshold": threshold, "coverage": 0.0, "accuracy": float("nan")}
    acc = sum(argmax(r) == t for t, r in kept) / len(kept)
    return {"threshold": threshold, "coverage": len(kept) / len(y_true), "accuracy": acc}


def bootstrap_ci(
    y_true: list[int], y_pred: list[int], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% confidence interval for accuracy, so small differences are not over-claimed."""
    rng = random.Random(seed)
    n = len(y_true)
    correct = [t == p for t, p in zip(y_true, y_pred)]
    samples = sorted(
        sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot) - 1]


def stratified_split(
    labels: list[int], val_fraction: float = 0.1, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Return (train_idx, val_idx) with each class represented in both."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        by_class[lab].append(i)
    train, val = [], []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n_val = max(1, math.floor(len(idxs) * val_fraction))
        val += idxs[:n_val]
        train += idxs[n_val:]
    return sorted(train), sorted(val)
