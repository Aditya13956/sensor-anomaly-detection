# Sensor Anomaly Detection: Isolation Forest vs. a PyTorch Autoencoder

![tests](https://github.com/Aditya13956/sensor-anomaly-detection/actions/workflows/ci.yml/badge.svg)

This repo benchmarks three unsupervised anomaly detectors on **real, labelled sensor and system-metric data**. It also serves the best one behind a small **FastAPI** service, packaged with **Docker**.

I built it to answer a question I kept running into while doing sensor-telemetry work: *on real industrial signals, does a deep model actually beat a classic Isolation Forest, and at what cost in false alarms?*

## Problem

Real sensors rarely come with fault labels, so detectors have to be **unsupervised**, and alerts have to be trustworthy. A detector that catches every fault but pages an engineer 200 times a week gets switched off.

## Data

[Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) (MIT licence), `realKnownCause` group: 7 real series (machine temperature, ambient temperature, CPU, EC2 latency, NYC taxi demand, keyboard-agent logs) with hand-labelled anomaly windows whose causes are known. The files are downloaded on first run and are **not** redistributed here.

## Approach

| Step | What happens |
|---|---|
| Fit | Each detector is fit **only on the first 15% of each series** (NAB's probationary period). Labels are never used for training. |
| Detectors | `rolling_zscore` (baseline), `isolation_forest` (scikit-learn, 8 window features), `conv_autoencoder` (1-D conv AE in PyTorch, score = reconstruction MSE). All use 48-point sliding windows and score causally (window ending at *t*). |
| Threshold | 99.5th percentile of the detector's scores on the fit slice. No label-based tuning. |
| Alerting | Flags closer than 48 points are merged into one alert event (debouncing). |
| Metrics | **Window recall** (labelled incidents with ≥1 alert), **false-alarm events**, point-wise F1, and threshold-free average precision (AP). |

## Results

These come from `python scripts/benchmark.py` (CPU, about 25 s for all 7 series). There are 18 labelled incidents in the scored part of the data.

| Detector | Incidents caught | Window recall | False-alarm events | Mean point F1 | Mean AP |
|---|---|---|---|---|---|
| Rolling z-score (baseline) | 15 / 18 | 0.83 | 171 | 0.11 | 0.13 |
| **Isolation Forest** | **16 / 18** | **0.89** | 89 | **0.23** | 0.28 |
| **Conv autoencoder (PyTorch)** | 11 / 18 | 0.61 | **54** | **0.23** | **0.34** |

Per-series numbers are in [`results/metrics.csv`](results/metrics.csv) and plots are in [`results/plots/`](results/plots/).

![machine temperature](results/plots/machine_temperature_system_failure.png)
*Machine temperature series. Red bands are labelled failures, the dashed line marks the end of the fit period, and orange lines are thresholds.*

### What I learned
- **Isolation Forest is the best default here.** It had the highest recall, it's cheap to fit (under 0.4 s per series), and it's easy to explain to a plant engineer.
- **The autoencoder ranks anomalies better (highest AP) and raises about 40% fewer false alarms than Isolation Forest, but it misses slow drifts.** For example, it scored 0/2 on ambient temperature, where the failure is a gradual shift that it learns to reconstruct.
- **The z-score baseline catches spikes but is very noisy** (171 false alarms), which is why a "just use 3-sigma" approach fails in practice.
- **All three methods miss the `rogue_agent_key_hold` incidents at this threshold.** A single global threshold is a real limitation. Next steps would be per-sensor thresholds or combining IF and AE scores.

## Run it

```bash
pip install -r requirements.txt          # CPU torch: add --index-url https://download.pytorch.org/whl/cpu
python scripts/benchmark.py              # reproduces results/
pytest -q                                # unit + API tests

# serve
uvicorn sad.api:app --app-dir src --port 8000
# or
docker build -t sensor-ad . && docker run -p 8000:8000 sensor-ad
```

```bash
curl -X POST localhost:8000/fit   -H 'content-type: application/json' \
     -d '{"detector":"isolation_forest","window":48,"values":[ ...≥200 readings... ]}'
curl -X POST localhost:8000/score -H 'content-type: application/json' \
     -d '{"values":[ ...new readings... ]}'
```

## Layout

```
src/sad/data.py        NAB download + label windows
src/sad/detectors.py   z-score, Isolation Forest, PyTorch conv autoencoder
src/sad/evaluate.py    label-free threshold, debouncing, event metrics
src/sad/api.py         FastAPI /fit, /score, /health
scripts/benchmark.py   full benchmark -> results/
tests/                 pytest (detectors, metrics, API)
```

## Credits

Data and labels: Numenta Anomaly Benchmark (Lavin & Ahmad, 2015), MIT licence. The code in this repo is my own.
