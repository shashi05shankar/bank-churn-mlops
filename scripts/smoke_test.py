"""Smoke-test a running churn API (local, container or server). Standard library only.

    python scripts/smoke_test.py --base-url http://127.0.0.1:8000
Exit code 0 only if every check passes. Uses synthetic customers; sends no real data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

SYNTHETIC = [
    {"Age": 42, "CreditScore": 600, "Tenure": 3, "Balance": 0.0, "EstimatedSalary": 50000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "Geography": "France", "Gender": "Female"},
    {"Age": 55, "CreditScore": 520, "Tenure": 1, "Balance": 130000.0, "EstimatedSalary": 42000.0, "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0, "Geography": "Germany", "Gender": "Female"},
    {"Age": 29, "CreditScore": 780, "Tenure": 8, "Balance": 25000.0, "EstimatedSalary": 98000.0, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1, "Geography": "Spain", "Gender": "Male"},
]  # fmt: skip


def call(base: str, method: str, path: str, body=None, timeout: float = 10.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={"content-type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw, status = resp.read(), resp.status
    except urllib.error.HTTPError as exc:
        raw, status = exc.read(), exc.code
    try:
        payload = json.loads(raw or b"null")
    except json.JSONDecodeError:  # e.g. the HTML Swagger page
        payload = raw.decode("utf-8", "replace")
    return status, payload, (time.perf_counter() - start) * 1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--wait", type=float, default=60, help="seconds to wait for /ready")
    a = ap.parse_args()
    base = a.base_url.rstrip("/")
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
        if not ok:
            failures.append(name)

    deadline = time.time() + a.wait
    while True:
        try:
            if call(base, "GET", "/ready")[0] == 200:
                break
        except OSError:
            pass
        if time.time() > deadline:
            print("FAIL  service never became ready")
            return 1
        time.sleep(1)

    s, p, ms = call(base, "GET", "/health")
    check("GET /health", s == 200 and p == {"status": "ok"}, f"({ms:.0f} ms)")
    s, p, _ = call(base, "GET", "/ready")
    check("GET /ready", s == 200 and p.get("ready") is True)
    s, info, _ = call(base, "GET", "/model-info")
    check(
        "GET /model-info",
        s == 200 and "threshold" in info,
        f"version={info.get('model_version')} threshold={info.get('threshold')}",
    )
    s, _, _ = call(base, "GET", "/docs")
    check("GET /docs (Swagger)", s == 200)

    singles = []
    for i, c in enumerate(SYNTHETIC):
        s, p, ms = call(base, "POST", "/predict", c)
        ok = (
            s == 200
            and 0 <= p["churn_probability"] <= 1
            and p["predicted_class"] == int(p["churn_probability"] >= p["threshold"])
        )
        check(
            f"POST /predict customer {i}",
            ok,
            f"p={p.get('churn_probability', float('nan')):.4f} class={p.get('predicted_class')} ({ms:.0f} ms)",
        )
        singles.append(p)
    check("customers get different scores", len({round(x["churn_probability"], 6) for x in singles}) == 3)
    check(
        "threshold matches /model-info",
        all(x["threshold"] == info["threshold"] and x["model_version"] == info["model_version"] for x in singles),
    )

    s, b, ms = call(base, "POST", "/predict-batch", {"customers": SYNTHETIC})
    same = s == 200 and all(
        abs(x["churn_probability"] - y["churn_probability"]) < 1e-12
        for x, y in zip(b["predictions"], singles, strict=True)
    )
    check("POST /predict-batch equals single predictions", same, f"({ms:.0f} ms)")

    for name, mutation in [
        ("unknown Geography", {"Geography": "Italy"}),
        ("Age below 18", {"Age": 10}),
        ("missing field", {"Balance": None}),
    ]:
        body = {**SYNTHETIC[0], **mutation}
        if name == "missing field":
            body.pop("Balance")
        s, _, _ = call(base, "POST", "/predict", body)
        check(f"invalid request rejected ({name})", s == 422, f"status={s}")
    s, _, _ = call(base, "POST", "/predict-batch", {"customers": []})
    check("empty batch rejected", s == 422)

    s, st, _ = call(base, "GET", "/stats")
    check(
        "GET /stats",
        s == 200 and st["requests_total"] > 0,
        f"p95={st['latency_ms']['p95']} ms errors={st['error_rate']}",
    )
    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
