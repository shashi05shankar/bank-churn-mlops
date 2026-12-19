"""Run the full experiment comparison and write reports/experiments/.

python scripts/run_experiments.py [--mlflow]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow  # noqa: E402
from churn import config as cfg  # noqa: E402
from churn.data import load_dataset  # noqa: E402
from churn.experiments import run_all  # noqa: E402
from churn.tracking import configure_mlflow  # noqa: E402

OUT = cfg.ROOT / "reports" / "experiments"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mlflow", action="store_true", help="also log each configuration as an MLflow run")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    res = run_all(load_dataset())
    table = res["table"]
    table.to_csv(OUT / "experiment_results.csv", index=False)
    res["grid_results"].sort_values("rank_test_score").to_csv(OUT / "gridsearch_results.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(
            {"gridsearch_vs_baseline": res["grid"], "baseline_at_threshold_0.25": res["baseline_at_0.25"]}, indent=2
        )
    )
    if args.mlflow:
        configure_mlflow(experiment="Bank-Customer-Churn-Experiments")
        for row in res["rows"]:
            with mlflow.start_run(run_name=row["configuration"]):
                mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)})
                mlflow.log_param("protocol", "stratified 80/20, 5-fold CV on train, threshold from OOF")
    import pandas as pd

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(table.round(4).to_string(index=False))
    print(json.dumps({"gridsearch_vs_baseline": res["grid"]}, indent=2))
    print(
        "baseline @0.25 on test:",
        {k: round(v, 6) if isinstance(v, float) else v for k, v in res["baseline_at_0.25"].items()},
    )


if __name__ == "__main__":
    main()
