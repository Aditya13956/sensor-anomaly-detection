"""Download and load series from the Numenta Anomaly Benchmark (NAB).

NAB (https://github.com/numenta/NAB, MIT licence) ships real sensor and
system-metric time series with hand-labelled anomaly windows. We download the
files on demand instead of vendoring them into this repo.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NAB_RAW = "https://raw.githubusercontent.com/numenta/NAB/master"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# The "realKnownCause" group: real-world series where the cause of each
# anomaly is known (machine failure, misconfiguration, ...).
REAL_KNOWN_CAUSE = [
    "machine_temperature_system_failure",
    "ambient_temperature_system_failure",
    "cpu_utilization_asg_misconfiguration",
    "ec2_request_latency_system_failure",
    "nyc_taxi",
    "rogue_agent_key_hold",
    "rogue_agent_key_updown",
]


@dataclass
class Series:
    name: str
    df: pd.DataFrame  # columns: timestamp, value, label (0/1)
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]

    @property
    def values(self) -> np.ndarray:
        return self.df["value"].to_numpy(dtype=np.float32)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy(dtype=np.int8)


def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed host)
            dest.write_bytes(r.read())
    return dest


def load_windows(data_dir: Path = DATA_DIR) -> dict:
    path = _fetch(f"{NAB_RAW}/labels/combined_windows.json", data_dir / "combined_windows.json")
    return json.loads(path.read_text())


def load_series(name: str, data_dir: Path = DATA_DIR) -> Series:
    key = f"realKnownCause/{name}.csv"
    csv = _fetch(f"{NAB_RAW}/data/{key}", data_dir / f"{name}.csv")
    df = pd.read_csv(csv, parse_dates=["timestamp"])
    windows = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in load_windows(data_dir)[key]]
    label = np.zeros(len(df), dtype=np.int8)
    for start, end in windows:
        label[((df["timestamp"] >= start) & (df["timestamp"] <= end)).to_numpy()] = 1
    df["label"] = label
    return Series(name=name, df=df, windows=windows)


def train_split(n: int, frac: float = 0.15) -> int:
    """Index where the unsupervised 'fit' period ends.

    NAB treats the first 15% of each file as a probationary period. We fit
    detectors only on that slice and score everything after it, so labels are
    never used for training or threshold selection.
    """
    return max(int(n * frac), 50)
