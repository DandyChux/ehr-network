from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, probabilities):
    # Tune only on validation predictions, never on test labels.
    candidates = np.linspace(0.05, 0.95, 19)
    scores = [
        f1_score(y_true, probabilities >= threshold, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def classification_metrics(y_true, probabilities, threshold):
    predictions = probabilities >= threshold
    result = {
        "auprc": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
        "positive_rate": float(np.mean(y_true)),
    }
    result["auroc"] = (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )
    return result


def bootstrap_auprc_ci(y_true, probabilities, seed=42, n_bootstrap=1000):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    scores = []

    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        sampled_y = y_true[indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        scores.append(average_precision_score(sampled_y, probabilities[indices]))

    if not scores:
        return float("nan"), float("nan")

    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)
