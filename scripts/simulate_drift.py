"""Reproducible SIMULATED drift experiment (see churn/monitoring/simulation.py).

    python scripts/simulate_drift.py
Writes reports/drift_simulation/*.json and summary.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config as cfg  # noqa: E402
from churn.data import load_dataset, split_xy, stratified_split  # noqa: E402
from churn.monitoring.run import monitor_batch, summary_line, write_report  # noqa: E402
from churn.monitoring.simulation import SCENARIOS  # noqa: E402
from churn.predictor import ChurnPredictor  # noqa: E402

OUT = cfg.ROOT / "reports" / "drift_simulation"


def main() -> None:
    predictor = ChurnPredictor.from_bundle()
    X, y = split_xy(load_dataset())
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    pool = X_test.sample(frac=1.0, random_state=cfg.RANDOM_SEED)  # 2000 held-out rows, shuffled
    batches = np.array_split(pool.index.to_numpy(), 4)
    lines = [
        "# Simulated drift experiment (NOT real production drift)\n",
        "Reference = training split (8000 rows). Each batch = 500 held-out customers with an injected shift. Labels are unchanged (covariate shift only).\n",
        "| scenario | status | alerts | key signals |",
        "|---|---|---|---|",
    ]
    for (name, fn), idx in zip(SCENARIOS.items(), batches, strict=True):
        # the label travels with each row, so resampling inside a scenario keeps X and y aligned
        batch = X_test.loc[idx[:500]].assign(**{cfg.TARGET: y_test.loc[idx[:500]]})
        shifted = fn(batch, rng).reset_index(drop=True)
        lab = shifted.pop(cfg.TARGET).to_numpy()
        rep = monitor_batch(shifted, predictor, reference=X_train, labels=lab, label=name)
        write_report(rep, OUT / f"{name}.json")
        print(summary_line(rep))
        for a in rep["alerts"]:
            print("   ALERT:", a)
        feats = rep.get("features", {})
        psi = ", ".join(f"{k} {v['psi']}" for k, v in feats.items() if v["status"] != "ok")
        perf = rep.get("performance", {})
        lines.append(
            f"| {name} | {rep['status']} | {len(rep['alerts'])} | PSI: {psi or 'none above 0.10'}; predicted churn {rep.get('prediction_drift', {}).get('cur_predicted_churn_rate', 'n/a')}; recall {perf.get('recall', 'n/a')} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
