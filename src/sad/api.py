"""FastAPI service: fit a detector on a reference window, then score new readings.

    uvicorn sad.api:app --app-dir src --port 8000

POST /fit    {"detector": "isolation_forest", "values": [...], "window": 48}
POST /score  {"values": [...]}  ->  scores, threshold, per-point alert flags
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sad.detectors import DETECTORS
from sad.evaluate import threshold_from_fit

app = FastAPI(title="Sensor anomaly detection", version="0.1.0")
_state: dict = {}


class FitRequest(BaseModel):
    detector: str = Field("isolation_forest", description=f"one of {sorted(DETECTORS)}")
    values: list[float] = Field(..., min_length=200, description="reference readings, assumed mostly normal")
    window: int = Field(48, ge=8, le=512)
    quantile: float = Field(0.995, gt=0.5, lt=1.0)


class ScoreRequest(BaseModel):
    values: list[float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "fitted": bool(_state), "detectors": sorted(DETECTORS)}


@app.post("/fit")
def fit(req: FitRequest) -> dict:
    if req.detector not in DETECTORS:
        raise HTTPException(400, f"unknown detector {req.detector!r}")
    if req.detector == "conv_autoencoder" and req.window % 4:
        raise HTTPException(400, "conv_autoencoder needs window divisible by 4")
    x = np.asarray(req.values, dtype=np.float32)
    det = DETECTORS[req.detector](size=req.window).fit(x)
    thr = threshold_from_fit(det.score(x)[req.window :], req.quantile)
    _state.update(detector=det, threshold=thr, window=req.window, name=req.detector)
    return {"detector": req.detector, "threshold": thr, "n_reference": len(x)}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    if not _state:
        raise HTTPException(409, "call /fit first")
    if len(req.values) < _state["window"]:
        raise HTTPException(400, f"need at least {_state['window']} values")
    s = _state["detector"].score(np.asarray(req.values, dtype=np.float32))
    return {
        "detector": _state["name"],
        "threshold": _state["threshold"],
        "scores": s.round(6).tolist(),
        "alerts": (s > _state["threshold"]).tolist(),
    }
