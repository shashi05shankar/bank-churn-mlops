"""OPTIONAL AWS Lambda entry point. UNVERIFIED: never deployed or run on AWS from this project.

It reuses ChurnPredictor and the API's pydantic model, so preprocessing is not duplicated.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from .api import CustomerFeatures
from .predictor import ChurnPredictor

_predictor: ChurnPredictor | None = None


def _get_predictor() -> ChurnPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ChurnPredictor.from_bundle()  # CHURN_MODEL_DIR, cached across warm invocations
    return _predictor


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def handler(event: dict[str, Any], context: Any = None) -> dict:
    payload = event.get("body", event)
    try:
        if isinstance(payload, str):
            payload = json.loads(payload)
        customer = CustomerFeatures.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        detail = (
            [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
            if isinstance(exc, ValidationError)
            else "malformed JSON"
        )
        return _response(422, {"error": "invalid input", "detail": detail})
    result = _get_predictor().predict_records([customer.model_dump()])[0]
    return _response(200, result.__dict__)
