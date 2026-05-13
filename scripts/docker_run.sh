#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-metaworld-algorithms:cuda12}"
GPU="${GPU:-all}"
SHM_SIZE="${SHM_SIZE:-16g}"
WORKDIR_IN_CONTAINER="/workspace/metaworld-algorithms"

TTY_ARGS=()
if [[ -t 0 && -t 1 ]]; then
  TTY_ARGS=(-it)
elif [[ ! -t 0 ]]; then
  TTY_ARGS=(-i)
fi

GPU_ARGS=(--gpus all)
if [[ "${GPU}" != "all" ]]; then
  GPU_ARGS=(--gpus "device=${GPU}")
fi

WANDB_ARGS=()
if [[ -f "${HOME}/.netrc" ]]; then
  WANDB_ARGS+=(-v "${HOME}/.netrc:/home/runner/.netrc:ro")
fi
for env_name in WANDB_API_KEY WANDB_ENTITY WANDB_PROJECT WANDB_MODE; do
  if [[ -n "${!env_name:-}" ]]; then
    WANDB_ARGS+=(-e "${env_name}=${!env_name}")
  fi
done

EXTRA_ARGS=()
if [[ -n "${DOCKER_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${DOCKER_EXTRA_ARGS}"
fi

if [[ "$#" -eq 0 ]]; then
  set -- bash
fi

exec docker run --rm "${TTY_ARGS[@]}" \
  "${GPU_ARGS[@]}" \
  --ipc=host \
  --shm-size="${SHM_SIZE}" \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${ROOT_DIR}:${WORKDIR_IN_CONTAINER}" \
  -w "${WORKDIR_IN_CONTAINER}" \
  -e PYTHONPATH="${WORKDIR_IN_CONTAINER}" \
  -e PYTHON_BIN=/opt/venv/bin/python \
  -e XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}" \
  -e XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.10}" \
  -e MUJOCO_GL="${MUJOCO_GL:-egl}" \
  -e PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}" \
  "${WANDB_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  "${IMAGE}" \
  "$@"
