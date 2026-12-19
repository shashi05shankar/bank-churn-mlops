# Simulated drift experiment (NOT real production drift)

Reference = training split (8000 rows). Each batch = 500 held-out customers with an injected shift. Labels are unchanged (covariate shift only).

| scenario | status | alerts | key signals |
|---|---|---|---|
| no_drift | ok | 0 | PSI: none above 0.10; predicted churn 0.308; recall 0.6053 |
| mild_drift | warn | 0 | PSI: Age 0.1162, Balance 0.142; predicted churn 0.37; recall 0.7126 |
| strong_drift | alert | 4 | PSI: Age 1.6881, Balance 0.9311, IsActiveMember 0.132, Geography 0.2717; predicted churn 0.718; recall 0.9859 |
| schema_break | alert | 3 | PSI: Geography 0.7046; predicted churn n/a; recall n/a |
