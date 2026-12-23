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
# Docker can accept and reset TCP connections before Uvicorn finishes loading.
wait_for_api() {
    local state
    for attempt in {1..60}; do
        state=$(docker inspect --format '{{.State.Running}}' "$cid") || return 1
        if [[ "$state" != true ]]; then
            echo "Контейнер остановился до запуска API" >&2
            return 1
        fi
        if curl --connect-timeout 1 --max-time 3 -fs "$base/health"; then
            echo
            return 0
        fi
        sleep 1
    done
    echo "API не ответил на /health за 60 попыток" >&2
    return 1
}
wait_for_api
curl --max-time 15 --fail --silent --show-error -H 'Content-Type: application/json' \
    --data-binary @examples/client.json "$base/predict"
printf '\nSwagger %s/docs\nОстановка: docker stop %s\n' "$base" "$cid"
