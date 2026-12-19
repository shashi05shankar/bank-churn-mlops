import json

import pytest
from fastapi.testclient import TestClient

from churn.api import create_app
from churn.predictor import ChurnPredictor


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "logs" / "api.jsonl"


@pytest.fixture
def client(bundle_dir, log_path):
    with TestClient(create_app(bundle_dir, log_path)) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path):
    with TestClient(create_app(tmp_path / "missing", tmp_path / "api.jsonl")) as c:
        yield c


def test_root_health_ready(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_swagger_and_openapi_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/", "/health", "/ready", "/model-info", "/predict", "/predict-batch"):
        assert p in paths


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["threshold"] == 0.25 and info["model_version"] == "ChurnModel/vTEST"
    assert len(info["input_features"]) == 10


def test_predict_response_contract(client, customer):
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_probability", "predicted_class", "prediction_label", "threshold", "model_version"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["predicted_class"] == int(body["churn_probability"] >= body["threshold"])
    assert "x-request-id" in r.headers


def test_predict_matches_direct_python_inference(client, bundle_dir, customer):
    direct = ChurnPredictor.from_bundle(bundle_dir).predict_records([customer])[0]
    api = client.post("/predict", json=customer).json()
    assert api["churn_probability"] == pytest.approx(direct.churn_probability, abs=1e-12)
    assert api["predicted_class"] == direct.predicted_class


def test_batch_matches_single_and_direct(client, bundle_dir, df):
    rows = df.head(40)[
        [
            "Age",
            "CreditScore",
            "Tenure",
            "Balance",
            "EstimatedSalary",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "Geography",
            "Gender",
        ]
    ]
    records = json.loads(rows.to_json(orient="records"))
    batch = client.post("/predict-batch", json={"customers": records}).json()
    direct = ChurnPredictor.from_bundle(bundle_dir).predict_frame(rows)
    assert batch["count"] == 40
    for got, (_, want) in zip(batch["predictions"], direct.iterrows(), strict=True):
        assert got["churn_probability"] == pytest.approx(want["churn_probability"], abs=1e-12)
        assert got["predicted_class"] == want["predicted_class"]
    single = client.post("/predict", json=records[7]).json()
    assert single["churn_probability"] == pytest.approx(batch["predictions"][7]["churn_probability"], abs=1e-12)


@pytest.mark.parametrize(
    "mutation",
    [
        {"Geography": "Italy"},
        {"Gender": "Other"},
        {"Age": 17},
        {"Age": 101},
        {"Age": "forty"},
        {"CreditScore": 200},
        {"Balance": -1},
        {"NumOfProducts": 0},
        {"HasCrCard": 2},
        {"IsActiveMember": "yes"},
        {"Tenure": -2},
        {"EstimatedSalary": None},
    ],
)
def test_invalid_values_rejected(client, customer, mutation):
    r = client.post("/predict", json={**customer, **mutation})
    assert r.status_code == 422
    assert all(set(e) == {"loc", "msg", "type"} for e in r.json()["detail"])  # no echo of submitted values


def test_missing_and_extra_fields_rejected(client, customer):
    missing = {k: v for k, v in customer.items() if k != "Balance"}
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**customer, "Complain": 1}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_malformed_json_and_wrong_content(client):
    r = client.post("/predict", content="{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert client.post("/predict", content="[]", headers={"content-type": "application/json"}).status_code == 422
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404


def test_batch_limits(client, customer):
    assert client.post("/predict-batch", json={"customers": []}).status_code == 422
    assert client.post("/predict-batch", json={"customers": [customer] * 1001}).status_code == 422
    assert (
        client.post("/predict-batch", json={"customers": [customer, dict(customer, Geography="Italy")]}).status_code
        == 422
    )


def test_not_ready_without_model(client_without_model, customer):
    assert client_without_model.get("/health").status_code == 200
    r = client_without_model.get("/ready")
    assert r.status_code == 503 and r.json()["ready"] is False
    assert client_without_model.post("/predict", json=customer).status_code == 503
    assert client_without_model.get("/model-info").status_code == 503


def test_model_loaded_once_at_startup(bundle_dir, log_path, customer):
    app = create_app(bundle_dir, log_path)
    with TestClient(app) as c:
        first = app.state.predictor
        c.post("/predict", json=customer)
        c.post("/predict", json=customer)
        assert app.state.predictor is first


def test_logs_contain_no_customer_data(client, customer, log_path):
    secret = dict(customer, Balance=123456.789, EstimatedSalary=98765.4321, Geography="Germany")
    client.post("/predict", json=secret)
    client.post("/predict", json={**secret, "Age": 5})  # invalid request
    text = log_path.read_text()
    for forbidden in ("123456.789", "98765.4321", "Germany", "Geography", "Balance", "EstimatedSalary"):
        assert forbidden not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["status"] for r in rows] == [200, 422]
    assert rows[0]["n_rows"] == 1 and len(rows[0]["probabilities"]) == 1
    assert {"latency_ms", "request_id", "path", "model_version"} <= set(rows[0])


def test_stats_counts_requests_and_errors(client, customer):
    client.post("/predict", json=customer)
    client.post("/predict", json={})
    s = client.get("/stats").json()
    assert s["requests_by_path"]["/predict"] == 2
    assert s["client_errors_4xx"] == 1 and s["server_errors_5xx"] == 0
    assert s["latency_ms"]["p95"] >= s["latency_ms"]["p50"] >= 0
