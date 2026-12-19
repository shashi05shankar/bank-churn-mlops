import importlib.util
import sys

import pandas as pd
import pytest

from churn import config as cfg


@pytest.fixture(scope="module")
def pipeline_module():
    spec = importlib.util.spec_from_file_location("churn_flows_pipeline", cfg.ROOT / "flows" / "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["churn_flows_pipeline"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_flows_are_importable_and_named(pipeline_module):
    assert pipeline_module.training_flow.name == "churn-training"
    assert pipeline_module.monitoring_flow.name == "churn-monitoring"
    assert pipeline_module.retraining_flow.name == "churn-retraining"


def test_monitoring_flow_logic_writes_report(pipeline_module, bundle_dir, df, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "REPORTS", tmp_path / "reports")
    sample = df.sample(400, random_state=1)
    csv = tmp_path / "current.csv"
    sample.to_csv(csv, index=False)
    rep = pipeline_module.monitoring_flow.fn(
        str(csv), model_dir=str(bundle_dir)
    )  # .fn = the plain function, no Prefect server
    assert rep["status"] in {"ok", "warn"}
    assert rep["n_current"] == 400 and "performance" in rep
    assert (tmp_path / "reports" / "monitor_current.json").exists()
    assert isinstance(pd.Series(rep["alerts"]), pd.Series)
