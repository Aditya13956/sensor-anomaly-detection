import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sad.detectors import DETECTORS  # noqa: E402
from sad.evaluate import debounce, event_metrics  # noqa: E402


def _signal(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.sin(t / 20) + 0.05 * rng.standard_normal(n)
    x[1200:1215] += 4.0  # injected fault
    labels = np.zeros(n, dtype=np.int8)
    labels[1195:1230] = 1
    return x.astype(np.float32), labels


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_flags_injected_fault(name):
    x, _ = _signal()
    kwargs = {"epochs": 5} if name == "conv_autoencoder" else {}
    det = DETECTORS[name](size=32, **kwargs).fit(x[:800])
    s = det.score(x)
    assert s.shape == x.shape
    assert s[1200:1215].max() > np.quantile(s[32:800], 0.99)


def test_event_metrics_counts_windows_and_false_alarms():
    labels = np.zeros(100, dtype=np.int8)
    labels[40:50] = 1
    scores = np.zeros(100)
    scores[45] = 1.0  # hit
    scores[80] = 1.0  # false alarm
    m = event_metrics(scores, labels, threshold=0.5)
    assert m["windows_detected"] == 1 and m["false_alarms"] == 1


def test_debounce_merges_close_alerts():
    pred = np.zeros(30, dtype=bool)
    pred[[5, 8, 25]] = True
    out = debounce(pred, gap=5)
    assert out[5:9].all() and not out[10:25].any()
