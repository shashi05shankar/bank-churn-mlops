#!/usr/bin/env bash
# Runs ON the deployment server (invoked over SSH by the CD workflow or by hand).
#   deploy_server.sh <image-tag> [project-dir]
# Expects in <project-dir>: docker-compose.yml, .env, and the image already loaded (docker load).
# Keeps the previously running tag in .previous_tag so `rollback` is one command.
set -euo pipefail

cmd="${1:?usage: deploy_server.sh <image-tag>|rollback [project-dir]}"
dir="${2:-$HOME/churn-api}"
cd "$dir"
port="$(grep -E '^API_PORT=' .env 2>/dev/null | cut -d= -f2 || true)"; port="${port:-8000}"

current() { grep -E '^IMAGE_TAG=' .env 2>/dev/null | cut -d= -f2 || true; }
set_tag() { touch .env; grep -v '^IMAGE_TAG=' .env > .env.tmp || true; echo "IMAGE_TAG=$1" >> .env.tmp; mv .env.tmp .env; }
healthy() { for _ in $(seq 1 40); do curl -fsS "http://127.0.0.1:${port}/ready" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }

if [ "$cmd" = "rollback" ]; then
  prev="$(cat .previous_tag 2>/dev/null || true)"
  [ -n "$prev" ] || { echo "no previous tag recorded"; exit 1; }
  new="$prev"
else
  new="$cmd"
fi

old="$(current)"
set_tag "$new"
docker compose up -d --no-build api
if healthy; then
  [ -n "$old" ] && [ "$old" != "$new" ] && echo "$old" > .previous_tag
  echo "deployed churn-api:${new} (previous: ${old:-none})"
else
  echo "health check failed for ${new}; restoring ${old:-none}" >&2
  if [ -n "$old" ]; then set_tag "$old"; docker compose up -d --no-build api; fi
  exit 1
fi
