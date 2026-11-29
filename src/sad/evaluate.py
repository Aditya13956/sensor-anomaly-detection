"""Label-free thresholding and event-level metrics.

Threshold: a high quantile of the detector's scores on the fit (probationary)
slice, so labels are never used to tune anything.

Metrics (computed on the scored slice only, i.e. after the fit period):
* window_recall  - fraction of labelled anomaly windows with >= 1 alert inside
* false_alarms   - alert *events* (runs of flagged points, after merging runs
                   closer than `gap` points) that do not overlap any labelled window
* point_f1       - classic point-wise F1, reported for reference
* auc_pr         - threshold-free average precision of the raw scores
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def threshold_from_fit(fit_scores: np.ndarray, q: float = 0.995) -> float:
    return float(np.quantile(fit_scores, q))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of consecutive True runs."""
    if not mask.any():
        return []
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def debounce(pred: np.ndarray, gap: int) -> np.ndarray:
    """Merge alert runs separated by fewer than `gap` quiet points into one event.

    Operators care about alert *events*, not individual flagged samples, so a
    burst of flags a few minutes apart should page someone once.
    """
    out = pred.copy()
    runs = _runs(pred)
    for (s0, e0), (s1, _) in zip(runs, runs[1:]):
        if s1 - e0 < gap:
            out[e0:s1] = True
    return out


def event_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float, gap: int = 0) -> dict:
    pred = scores > threshold
    if gap:
        pred = debounce(pred, gap)
    windows = _runs(labels.astype(bool))
    alerts = _runs(pred)
    hit = sum(pred[s:e].any() for s, e in windows)
    false_alarms = sum(not labels[s:e].any() for s, e in alerts)
    out = {
        "windows": len(windows),
        "windows_detected": int(hit),
        "window_recall": hit / len(windows) if windows else float("nan"),
        "false_alarms": int(false_alarms),
        "point_f1": f1_score(labels, pred, zero_division=0),
        "auc_pr": average_precision_score(labels, scores) if labels.any() else float("nan"),
    }
    return out
