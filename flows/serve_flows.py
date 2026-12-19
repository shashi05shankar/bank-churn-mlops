"""Serve the monitoring flow on a schedule (daily 06:00) with Prefect's built-in scheduler.

    python flows/serve_flows.py --csv path/to/latest_customers.csv

Keep this process running (or run it as a service). The retraining flow is deliberately NOT
scheduled: retraining is triggered by an alert and ends in a human approval.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import monitoring_flow  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--cron", default="0 6 * * *")
    a = p.parse_args()
    monitoring_flow.serve(name="daily-churn-monitoring", cron=a.cron, parameters={"current_csv": a.csv})
