"""Run every detector on every NAB realKnownCause series and write results/.

    python scripts/benchmark.py            # all series
    python scripts/benchmark.py --series machine_temperature_system_failure
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sad.data import REAL_KNOWN_CAUSE, load_series, train_split  # noqa: E402
from sad.detectors import DETECTORS  # noqa: E402
from sad.evaluate import event_metrics, threshold_from_fit  # noqa: E402

RESULTS = ROOT / "results"


def plot(series, scored_from, scores_by_det, thresholds, path: Path) -> None:
    fig, axes = plt.subplots(len(scores_by_det) + 1, 1, figsize=(12, 2.2 * (len(scores_by_det) + 1)), sharex=True)
    ts = series.df["timestamp"]
    axes[0].plot(ts, series.values, lw=0.6, color="black")
    axes[0].set_title(series.name)
    for ax in axes:
        for a, b in series.windows:
            ax.axvspan(a, b, color="tab:red", alpha=0.15)
        ax.axvline(ts.iloc[scored_from], color="grey", ls="--", lw=0.8)
    for ax, (name, s) in zip(axes[1:], scores_by_det.items()):
        ax.plot(ts, s, lw=0.6)
        ax.axhline(thresholds[name], color="tab:orange", lw=0.8)
        ax.set_ylabel(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--series", nargs="*", default=REAL_KNOWN_CAUSE)
    p.add_argument("--window", type=int, default=48)
    p.add_argument("--quantile", type=float, default=0.995)
    p.add_argument("--gap", type=int, default=48, help="merge alerts closer than this many points")
    args = p.parse_args()

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "plots").mkdir(exist_ok=True)
    rows = []
    for name in args.series:
        s = load_series(name)
        x, y = s.values, s.labels
        k = train_split(len(x))
        scores, thr = {}, {}
        for det_name, cls in DETECTORS.items():
            t0 = time.perf_counter()
            det = cls(size=args.window).fit(x[:k])
            sc = det.score(x)
            thr[det_name] = threshold_from_fit(sc[args.window : k], args.quantile)
            scores[det_name] = sc
            m = event_metrics(sc[k:], y[k:], thr[det_name], gap=args.gap)
            rows.append({"series": name, "detector": det_name, **m, "seconds": time.perf_counter() - t0})
            print(f"{name:40s} {det_name:18s} recall={m['window_recall']:.2f} "
                  f"FA={m['false_alarms']:3d} F1={m['point_f1']:.3f} AP={m['auc_pr']:.3f}")
        plot(s, k, scores, thr, RESULTS / "plots" / f"{name}.png")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "metrics.csv", index=False, float_format="%.4f")
    summary = df.groupby("detector").agg(
        windows=("windows", "sum"), detected=("windows_detected", "sum"),
        false_alarms=("false_alarms", "sum"), mean_point_f1=("point_f1", "mean"),
        mean_auc_pr=("auc_pr", "mean"),
    )
    summary["window_recall"] = summary["detected"] / summary["windows"]
    summary.to_csv(RESULTS / "summary.csv", float_format="%.4f")
    print("\n", summary.round(3).to_string())


if __name__ == "__main__":
    main()
