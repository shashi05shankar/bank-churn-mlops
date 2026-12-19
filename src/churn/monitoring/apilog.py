"""Summarise the API's JSONL request log (counts, errors, latency, score distribution)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_log(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written last line must not break monitoring
    return rows


def summarise(path: Path | str) -> dict:
    rows = read_log(path)
    api = [r for r in rows if r["path"] in ("/predict", "/predict-batch")]
    if not rows:
        return {"requests_total": 0, "note": "no log entries"}
    lat = np.array([r["latency_ms"] for r in api]) if api else np.array([0.0])
    errors = [r for r in rows if r["status"] >= 400]
    probs = np.array([p for r in api for p in r["probabilities"]])
    by_path: dict[str, int] = {}
    for r in rows:
        by_path[r["path"]] = by_path.get(r["path"], 0) + 1
    return {
        "requests_total": len(rows),
        "requests_by_path": by_path,
        "prediction_requests": len(api),
        "rows_scored": int(sum(r["n_rows"] for r in api)),
        "errors_4xx": sum(400 <= r["status"] < 500 for r in rows),
        "errors_5xx": sum(r["status"] >= 500 for r in rows),
        "error_rate": round(len(errors) / len(rows), 4),
        "latency_ms_prediction": {
            "p50": round(float(np.percentile(lat, 50)), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
            "p99": round(float(np.percentile(lat, 99)), 2),
        },
        "scored_probability_mean": round(float(probs.mean()), 4) if len(probs) else None,
        "model_versions_seen": sorted({r["model_version"] for r in api if r.get("model_version")}),
    }


def probabilities_from_log(path: Path | str) -> np.ndarray:
    return np.array(
        [p for r in read_log(path) if r["path"] in ("/predict", "/predict-batch") for p in r["probabilities"]]
    )
