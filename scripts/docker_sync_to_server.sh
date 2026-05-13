#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  echo "Usage: $0 user@server [remote_dir]" >&2
  exit 2
fi

REMOTE="$1"
REMOTE_DIR="${2:-~/metaworld-algorithms-clean}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rsync -az --delete \
  --exclude ".git" \
  --exclude ".venv" \
  --exclude "__pycache__" \
  --exclude ".pytest_cache" \
  --exclude "run_results" \
  --exclude "run_logs*" \
  --exclude "MUJOCO_LOG.TXT" \
  "${ROOT_DIR}/" "${REMOTE}:${REMOTE_DIR}/"

echo "Synced code to ${REMOTE}:${REMOTE_DIR}"
echo "Remote build command:"
echo "  ssh ${REMOTE} 'cd ${REMOTE_DIR} && scripts/docker_build.sh'"
