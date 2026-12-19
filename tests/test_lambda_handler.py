"""The optional Lambda entry point (tested locally only; never deployed)."""

import json

import pytest

from churn import lambda_handler
from churn.api import create_app  # noqa: F401  (ensures the shared request model imports)


@pytest.fixture(autouse=True)
def _model(bundle_dir, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(bundle_dir))
    monkeypatch.setattr("churn.config.MODEL_DIR", bundle_dir)
    monkeypatch.setattr(lambda_handler, "_predictor", None)


def test_direct_and_api_gateway_events_agree(customer):
    direct = lambda_handler.handler(customer)
    gateway = lambda_handler.handler({"body": json.dumps(customer)})
    assert direct["statusCode"] == gateway["statusCode"] == 200
    a, b = json.loads(direct["body"]), json.loads(gateway["body"])
    assert a == b and a["threshold"] == 0.25 and 0 <= a["churn_probability"] <= 1


def test_invalid_payloads_return_422(customer):
    assert lambda_handler.handler({**customer, "Geography": "Italy"})["statusCode"] == 422
    assert lambda_handler.handler({"body": "{oops"})["statusCode"] == 422
    assert lambda_handler.handler({})["statusCode"] == 422
