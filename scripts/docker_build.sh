#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-metaworld-algorithms:cuda12}"
USER_ID="${DOCKER_USER_ID:-$(id -u)}"
GROUP_ID="${DOCKER_GROUP_ID:-$(id -g)}"
USER_NAME="${DOCKER_USER_NAME:-runner}"

docker build \
  --build-arg USER_ID="${USER_ID}" \
  --build-arg GROUP_ID="${GROUP_ID}" \
  --build-arg USER_NAME="${USER_NAME}" \
  -t "${IMAGE}" \
  "${ROOT_DIR}"

echo "Built ${IMAGE}"
