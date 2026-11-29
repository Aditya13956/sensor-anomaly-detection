import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sad.api import app  # noqa: E402


def test_fit_then_score():
    c = TestClient(app)
    x = np.sin(np.arange(600) / 20).tolist()
    r = c.post("/fit", json={"detector": "isolation_forest", "values": x, "window": 32})
    assert r.status_code == 200, r.text
    y = x[:200]
    y[150] += 5
    r = c.post("/score", json={"values": y})
    body = r.json()
    assert r.status_code == 200 and len(body["scores"]) == 200
    assert body["alerts"][150]
