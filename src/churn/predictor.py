"""ChurnPredictor: the single inference path for the API, batch jobs and registry checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .bundle import load_bundle
from .data import validate_features_frame
from .evaluation import apply_threshold

LABELS = {0: "Will Stay", 1: "Will Churn"}


@dataclass
class Prediction:
    churn_probability: float
    predicted_class: int
    prediction_label: str
    threshold: float
    model_version: str


class ChurnPredictor:
    def __init__(self, pipeline, metadata: dict):
        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = float(metadata["threshold"])
        self.model_version = str(metadata.get("model_version", "unversioned"))

    @classmethod
    def from_bundle(cls, bundle_dir: Path | str | None = None, allow_version_mismatch: bool = False) -> ChurnPredictor:
        pipeline, metadata = load_bundle(bundle_dir or cfg.MODEL_DIR, allow_version_mismatch=allow_version_mismatch)
        return cls(pipeline, metadata)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        validate_features_frame(frame)
        return self.pipeline.predict_proba(frame[cfg.FEATURES])[:, 1]

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Probability, thresholded class, label, threshold and model version per row."""
        proba = self.predict_proba(frame)
        classes = apply_threshold(proba, self.threshold)
        return pd.DataFrame(
            {
                "churn_probability": proba,
                "predicted_class": classes,
                "prediction_label": [LABELS[int(c)] for c in classes],
                "threshold": self.threshold,
                "model_version": self.model_version,
            },
            index=frame.index,
        )

    def predict_records(self, records: list[dict]) -> list[Prediction]:
        out = self.predict_frame(pd.DataFrame(records))
        return [Prediction(**row) for row in out.to_dict("records")]
