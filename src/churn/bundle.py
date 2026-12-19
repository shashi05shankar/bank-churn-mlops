"""Model bundle = fitted sklearn Pipeline + metadata (threshold, version, schema).

A bundle is a plain directory with `model.joblib` and `metadata.json`. It is the
unit that gets baked into the Docker image and loaded by the API and batch job.
"""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from . import config as cfg

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


class ModelVersionMismatch(RuntimeError):
    """The environment's scikit-learn differs from the one that trained the model."""


def library_versions() -> dict:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def input_schema() -> dict:
    return {
        "features": list(cfg.FEATURES),
        "numeric": list(cfg.NUMERIC_FEATURES),
        "binary": list(cfg.BINARY_FEATURES),
        "categorical": {k: list(v) for k, v in cfg.CATEGORIES.items()},
        "numeric_bounds": {k: list(v) for k, v in cfg.NUMERIC_BOUNDS.items()},
        "excluded_columns": dict(cfg.EXCLUDED_COLUMNS),
    }


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def write_bundle(pipeline, metadata: dict, out_dir: Path | str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / MODEL_FILE)
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return out


def read_metadata(bundle_dir: Path | str) -> dict:
    return json.loads((Path(bundle_dir) / METADATA_FILE).read_text(encoding="utf-8"))


def load_bundle(bundle_dir: Path | str, allow_version_mismatch: bool = False):
    """Return (pipeline, metadata). Refuses a different scikit-learn version by default."""
    bundle_dir = Path(bundle_dir)
    metadata = read_metadata(bundle_dir)
    trained_with = metadata.get("library_versions", {}).get("scikit-learn")
    if trained_with and trained_with != sklearn.__version__ and not allow_version_mismatch:
        raise ModelVersionMismatch(
            f"model trained with scikit-learn {trained_with}, running {sklearn.__version__}. "
            "Install the pinned requirements or retrain."
        )
    return joblib.load(bundle_dir / MODEL_FILE), metadata


def base_metadata(**extra) -> dict:
    return {
        "model_name": cfg.REGISTERED_MODEL_NAME,
        "created_at": utc_now(),
        "library_versions": library_versions(),
        "input_schema": input_schema(),
        "random_seed": cfg.RANDOM_SEED,
        **extra,
    }
