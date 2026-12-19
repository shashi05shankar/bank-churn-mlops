"""FastAPI service. Loads the model bundle once at startup; every request uses ChurnPredictor.

Logging policy: request logs hold ids, timings, counts and predicted probabilities only.
Customer feature values are never written to logs.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from . import config as cfg
from .bundle import ModelVersionMismatch
from .data import DataValidationError
from .predictor import ChurnPredictor

logger = logging.getLogger("churn.api")


def _bounds(name: str) -> dict:
    lo, hi = cfg.NUMERIC_BOUNDS[name]
    out = {"allow_inf_nan": False}
    if lo is not None:
        out["ge"] = lo
    if hi is not None:
        out["le"] = hi
    return out


class CustomerFeatures(BaseModel):
    """The ten original customer features. No manual encoding by the caller."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Age": 42,
                "CreditScore": 600,
                "Tenure": 3,
                "Balance": 0.0,
                "EstimatedSalary": 50000.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "Geography": "France",
                "Gender": "Female",
            }
        },
    )
    Age: int = Field(**_bounds("Age"), description="years")
    CreditScore: int = Field(**_bounds("CreditScore"))
    Tenure: int = Field(**_bounds("Tenure"), description="years with the bank")
    Balance: float = Field(**_bounds("Balance"))
    EstimatedSalary: float = Field(**_bounds("EstimatedSalary"))
    NumOfProducts: int = Field(**_bounds("NumOfProducts"))
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    Geography: Literal[*cfg.CATEGORIES["Geography"]]
    Gender: Literal[*cfg.CATEGORIES["Gender"]]


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    predicted_class: Literal[0, 1]
    prediction_label: Literal["Will Stay", "Will Churn"]
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=cfg.MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class Stats:
    """In-memory counters for /stats (reset on restart; the JSONL log is the durable record)."""

    def __init__(self) -> None:
        self.started = time.time()
        self.lock = threading.Lock()
        self.requests = 0
        self.client_errors = 0
        self.server_errors = 0
        self.by_path: dict[str, int] = {}
        self.latencies_ms: deque[float] = deque(maxlen=10_000)

    def record(self, path: str, status: int, latency_ms: float) -> None:
        with self.lock:
            self.requests += 1
            self.by_path[path] = self.by_path.get(path, 0) + 1
            self.client_errors += 400 <= status < 500
            self.server_errors += status >= 500
            self.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
            total = max(self.requests, 1)
            return {
                "uptime_seconds": round(time.time() - self.started, 1),
                "requests_total": self.requests,
                "requests_by_path": dict(self.by_path),
                "client_errors_4xx": self.client_errors,
                "server_errors_5xx": self.server_errors,
                "error_rate": round((self.client_errors + self.server_errors) / total, 4),
                "latency_ms": {
                    "p50": round(float(np.percentile(lat, 50)), 2),
                    "p95": round(float(np.percentile(lat, 95)), 2),
                    "max": round(float(lat.max()), 2),
                },
            }


def create_app(model_dir: Path | str | None = None, log_path: Path | str | None = None) -> FastAPI:
    bundle_dir = Path(model_dir) if model_dir else cfg.MODEL_DIR
    request_log = Path(log_path) if log_path else cfg.API_LOG_PATH
    log_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        app.state.load_error = None
        try:
            app.state.predictor = ChurnPredictor.from_bundle(bundle_dir)
            logger.info("model loaded: %s", app.state.predictor.model_version)
        except (FileNotFoundError, ModelVersionMismatch) as exc:
            app.state.load_error = type(exc).__name__
            logger.error("model not loaded (%s)", app.state.load_error)
        request_log.parent.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(
        title="Bank Customer Churn API",
        version=__version__,
        description="Scores customers with a scikit-learn Pipeline (OneHotEncoder + StandardScaler + LogisticRegression).",
        lifespan=lifespan,
    )
    app.state.stats = Stats()

    def predictor() -> ChurnPredictor:
        p = app.state.predictor
        if p is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return p

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.n_rows = 0
        request.state.probabilities = []
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:  # noqa: BLE001
            logger.exception("unhandled error (request_id=%s)", request_id)
            response = JSONResponse({"detail": "internal server error", "request_id": request_id}, status_code=500)
            status = 500
        latency_ms = (time.perf_counter() - start) * 1000
        response.headers["x-request-id"] = request_id
        app.state.stats.record(request.url.path, status, latency_ms)
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": status,
            "latency_ms": round(latency_ms, 3),
            "n_rows": request.state.n_rows,
            "probabilities": [round(float(p), 6) for p in request.state.probabilities[: cfg.MAX_BATCH_SIZE]],
            "model_version": getattr(app.state.predictor, "model_version", None),
        }
        try:
            with log_lock, request_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            logger.warning("could not write request log")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        # Return where/why only; never echo submitted values back or into logs.
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(DataValidationError)
    async def data_validation_handler(request: Request, exc: DataValidationError):
        return JSONResponse(
            status_code=422, content={"detail": [{"loc": ["body"], "msg": str(exc), "type": "data_validation"}]}
        )

    @app.get("/", tags=["info"])
    def root():
        return {
            "service": "Bank Customer Churn API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
        }

    @app.get("/health", tags=["ops"])
    def health():
        """Liveness: the process is up (does not check the model)."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready():
        """Readiness: 200 only when the model is loaded."""
        p = app.state.predictor
        if p is None:
            return JSONResponse(
                status_code=503, content={"ready": False, "reason": app.state.load_error or "model not loaded"}
            )
        return {"ready": True, "model_version": p.model_version}

    @app.get("/model-info", tags=["info"])
    def model_info():
        p = predictor()
        m = p.metadata
        return {
            "model_name": m.get("model_name"),
            "model_version": p.model_version,
            "registry_version": m.get("registry_version"),
            "threshold": p.threshold,
            "threshold_strategy": m.get("threshold_strategy"),
            "trained_at": m.get("created_at"),
            "git_commit": m.get("git_commit"),
            "data_sha256": m.get("data_sha256"),
            "input_features": m.get("input_schema", {}).get("features"),
            "metrics": m.get("metrics"),
            "library_versions": m.get("library_versions"),
        }

    @app.get("/stats", tags=["ops"])
    def stats():
        """In-process request counts, error rate and latency percentiles since startup."""
        return app.state.stats.snapshot()

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(customer: CustomerFeatures, request: Request):
        p = predictor()
        out = p.predict_records([customer.model_dump()])[0]
        request.state.n_rows = 1
        request.state.probabilities = [out.churn_probability]
        return PredictionResponse(**out.__dict__)

    @app.post("/predict-batch", response_model=BatchResponse, tags=["inference"])
    def predict_batch(batch: BatchRequest, request: Request):
        p = predictor()
        outs = p.predict_records([c.model_dump() for c in batch.customers])
        request.state.n_rows = len(outs)
        request.state.probabilities = [o.churn_probability for o in outs]
        return BatchResponse(count=len(outs), predictions=[PredictionResponse(**o.__dict__) for o in outs])

    return app


app = create_app()
