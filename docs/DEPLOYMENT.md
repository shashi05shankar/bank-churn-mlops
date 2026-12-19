# Deployment

**Status: nothing in this document has been deployed.** Docker is not installed on the development machine, no GitHub repository exists yet,
and no production-server details have been provided. Everything below is prepared, reviewed code and a procedure, not a record of a deployment.

## 1. What is deployed where (target design)

```
developer machine ──git push──► GitHub ──ci.yml──► image artifact (tag = commit SHA)
                                                      │  manual run + reviewer approval (cd.yml)
                                                      ▼
                                  target server (SSH key only, isolated directory ~/churn-api)
                                      docker compose: churn-api bound to 127.0.0.1:<approved port>
```

- The API listens on loopback only. Making it reachable (reverse proxy, firewall rule, VPN) is a decision for the server owners.
- MLflow is not deployed to the server and is never exposed publicly. The server only needs the exported bundle baked into the image.
- No customer data is stored or sent; verification uses the three synthetic customers in `scripts/smoke_test.py`.

## 2. Information needed from you before any server access

I will not connect to, scan or change any server until I have these. Please send them (never passwords or private keys in chat):

1. Operating system and version of the server
2. Hostname or IP, and whether it is reachable only from the internal network/VPN
3. The SSH username you are authorised to use
4. The approved authentication method (SSH key pair is assumed; a passphrase-protected key and `ssh-agent` is best)
5. Which ports you are allowed to use for the API (and SSH port if not 22)
6. Whether Docker (and the compose plugin) is installed and whether your user may run it (`docker` group)
7. CPU, RAM and free disk (the container needs roughly 1 CPU, 512 MB RAM and 1 GB disk)
8. Whether you have `sudo`, and whether sudo is allowed for this project (none is required if Docker works for your user)
9. Deployment, network and security policies, and who must approve a deployment

## 3. Planned procedure once access is approved

1. **Read-only assessment** (no changes): `uname -a; cat /etc/os-release; nproc; free -h; df -h ~; docker --version; docker compose version; ss -ltn` and `id` (group membership). Results are shown to you.
2. **Proposal**: the exact directory (`~/churn-api`), port, files that will be created, and commands that will run. Nothing shared is modified: no system configs, firewall rules, other users' files or services.
3. **Your approval**, then deployment through `cd.yml` or manually with `scripts/deploy_server.sh`.
4. **Verification** with `scripts/smoke_test.py` through an SSH tunnel (so the API is never publicly exposed): health, readiness, model info, three synthetic predictions, batch consistency, invalid inputs rejected.
5. **Rollback rehearsal**: deploy tag B over tag A, run `deploy_server.sh rollback`, check `/model-info` shows A again.

## 4. One-time GitHub setup (CD)

Repository -> Settings:

| Item | Value |
|---|---|
| Environment | `production-server` with **required reviewers** |
| Environment secret `DEPLOY_SSH_KEY` | a dedicated deploy key for the server (private key); public half in the server's `authorized_keys` for the deploy user |
| Environment secret `DEPLOY_KNOWN_HOSTS` | output of `ssh-keyscan -p PORT HOST`, **verified against the server's real fingerprint** |
| Variables | `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_PORT` (default 22), `DEPLOY_DIR` (default `~/churn-api`) |

The runner must be able to reach the server. If the target server is only on an internal network, GitHub-hosted runners cannot reach it; a self-hosted runner inside the network or a manual deployment (section 5) is needed. This is the most likely practical obstacle.

## 5. Manual deployment (works without GitHub)

On a machine with Docker, after `python scripts/build_bundle.py --approved-by NAME`:

```bash
docker build -t churn-api:$(git rev-parse --short HEAD) .
docker save churn-api:<tag> | gzip > churn-api.tar.gz
scp churn-api.tar.gz docker-compose.yml scripts/deploy_server.sh user@server:~/churn-api/
ssh user@server 'cd ~/churn-api && gunzip -c churn-api.tar.gz | docker load && bash deploy_server.sh <tag>'
ssh -L 18000:127.0.0.1:8000 user@server        # then, locally:
python scripts/smoke_test.py --base-url http://127.0.0.1:18000
```

`deploy_server.sh` records the current tag in `.previous_tag`, starts the new one, waits up to 80 s for `/ready`, and restores the previous tag if the health check fails.
`bash deploy_server.sh rollback` redeploys the recorded previous tag.

## 6. Local run commands

Without Docker (what was actually executed): see README. With Docker (not executed here):

```powershell
python scripts/build_bundle.py --approved-by your-name
docker compose up -d --build
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
docker compose logs api
docker compose down
```

## 7. Container hardening included

Non-root user (uid 10001), read-only root filesystem with a writable log volume and `/tmp`, `no-new-privileges`, loopback-only port mapping, allow-list `.dockerignore`
(no data, notebooks, secrets or MLflow store in the image), health check on `/ready`, pinned dependencies, no credentials in the image or compose file.

## 8. Security notes

- No credentials are stored in the repository; `.env` and key files are git-ignored; `.env.example` holds ports only.
- The API has **no authentication**. Anyone who can reach the port can request predictions. Keep it on loopback/internal network or add a reverse proxy with authentication.
- Request logs record timestamp, path, status, latency, probability and model version, not customer features.
- The model file is loaded with joblib (pickle). Only deploy bundles built by your own CI.
- Dependency pins were not scanned for vulnerabilities (no `pip-audit` run).

## 9. Optional: AWS Lambda

`src/churn/lambda_handler.py` exists and the handler is unit-tested locally. It has never been built as an image or deployed. The original AWS workflow was removed from CI/CD.

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `/ready` returns 503 | `models/champion` missing or built with a different scikit-learn; run `build_bundle.py` with the pinned environment |
| `ModelVersionMismatch` at startup | deliberate: the bundle records scikit-learn 1.7.2; reinstall pinned requirements or rebuild the bundle |
| `build_bundle.py` exits with code 2 | a promotion gate failed; the printed check table shows which; no bundle is written |
| First MLflow run takes minutes | database creation and cold file cache; later runs are fast |
| `pip install` fails on Python < 3.12 | pins target Python 3.14; use the same version or re-pin and re-run the tests |
| CD cannot reach the server | GitHub-hosted runner vs internal network; use a self-hosted runner or the manual procedure |
| Port already in use | change `API_PORT` in `.env` |
