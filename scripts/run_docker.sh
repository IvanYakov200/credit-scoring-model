#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
port="${PORT:-8000}"
if ! command -v docker >/dev/null || ! docker info >/dev/null 2>&1; then
    echo "Запустите Docker Engine или Docker Desktop" >&2
    exit 1
fi
if [[ ! -s models/credit_default_model.joblib ]]; then
    echo "Сначала выполните dvc repro" >&2
    exit 1
fi
docker build --tag credit-scoring:local .
cid=$(docker run --rm --detach -p "127.0.0.1:${port}:8000" credit-scoring:local)
trap 'docker logs "$cid" || true; docker stop "$cid" >/dev/null || true' ERR
base="http://127.0.0.1:${port}"
curl --retry 30 --retry-connrefused --retry-delay 1 --max-time 5 -fsS "$base/health"
echo
curl --fail --silent --show-error -H 'Content-Type: application/json' \
    --data-binary @examples/client.json "$base/predict"
printf '\nSwagger %s/docs\nОстановка: docker stop %s\n' "$base" "$cid"
