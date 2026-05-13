#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-metaworld-algorithms:cuda12}"
PROJECT="${WANDB_PROJECT:-mt50_clean_critic_dominance_week0508}"
ENTITY="${WANDB_ENTITY:-famouskawon}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/run_results/mt50_100m_soft_clean_vs_baseline_week0509}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/run_logs_mt50_100m_soft_clean_vs_baseline_week0509_docker}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

TOTAL_STEPS="${TOTAL_STEPS:-100000000}"
EVAL_FREQ="${EVAL_FREQ:-400}"
BUFFER_SIZE="${BUFFER_SIZE:-1000000}"
BATCH_SIZE="${BATCH_SIZE:-1250}"
WARMSTART_STEPS="${WARMSTART_STEPS:-50000}"
MEM_FRACTION="${XLA_MEM_FRACTION:-0.10}"
SHM_SIZE="${SHM_SIZE:-16g}"
WORKDIR_IN_CONTAINER="/workspace/metaworld-algorithms"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"

BASE_ARGS=(
  --track
  --wandb-project "${PROJECT}"
  --wandb-entity "${ENTITY}"
  --total-steps "${TOTAL_STEPS}"
  --evaluation-frequency "${EVAL_FREQ}"
  --buffer-size "${BUFFER_SIZE}"
  --batch-size "${BATCH_SIZE}"
  --warmstart-steps "${WARMSTART_STEPS}"
  --data-dir "${WORKDIR_IN_CONTAINER}/run_results/$(basename "${RUN_DIR}")"
)

CLEAN_METHOD_ARGS=(
  --critic-scale-method shared_ema_unitgrad
  --critic-scale-warmup-steps 1000000
  --xtd-predictor-enabled
  --xtd-predictor-mode pos
  --xtd-predictor-expectile 0.75
  --xtd-predictor-ema-tau 0.99
  --xtd-predictor-warmup-steps 1000000
  --xtd-probe-enabled
  --xtd-probe-batch-size 4000
  --xtd-activity-score-mode positive_ratio
  --trajectory-return-sampling-enabled
  --trajectory-return-adaptive-mix-enabled
  --trajectory-return-sampling-warmup-steps 2000000
  --trajectory-return-weight-beta 1.0
  --trajectory-return-min-score 1e-2
  --trajectory-return-candidate-size 8192
  --task-dropout-enabled
  --task-dropout-location hidden
  --no-task-dropout-actor-enabled
  --task-dropout-critic-enabled
  --task-dropout-actor-base-rate 0.0
  --task-dropout-critic-base-rate 0.10
  --task-dropout-max-rate 0.25
  --task-dropout-warmup-steps 5000000
  --task-dropout-ramp-steps 5000000
)

COMMON_DOCKER_ARGS=(
  --ipc=host
  --shm-size="${SHM_SIZE}"
  --ulimit memlock=-1
  --ulimit stack=67108864
  -v "${ROOT_DIR}:${WORKDIR_IN_CONTAINER}"
  -w "${WORKDIR_IN_CONTAINER}"
  -e PYTHONPATH="${WORKDIR_IN_CONTAINER}"
  -e PYTHON_BIN=/opt/venv/bin/python
  -e XLA_PYTHON_CLIENT_PREALLOCATE=false
  -e XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION}"
  -e MUJOCO_GL="${MUJOCO_GL:-egl}"
  -e PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
  -e WANDB_PROJECT="${PROJECT}"
  -e WANDB_ENTITY="${ENTITY}"
)

if [[ -f "${HOME}/.netrc" ]]; then
  COMMON_DOCKER_ARGS+=(-v "${HOME}/.netrc:/home/runner/.netrc:ro")
fi
for env_name in WANDB_API_KEY WANDB_MODE; do
  if [[ -n "${!env_name:-}" ]]; then
    COMMON_DOCKER_ARGS+=(-e "${env_name}=${!env_name}")
  fi
done

RUN_INDEX="${LOG_DIR}/mt50_100m_soft_clean_vs_baseline_8gpu_docker_runs.csv"
{
  echo "gpu,seed,variant,run_name,container,log_hint"
} > "${RUN_INDEX}"

launch_run() {
  local gpu="$1"
  local seed="$2"
  local variant="$3"
  local run_name="$4"
  shift 4
  local container_name="mwa_${RUN_TAG}_${run_name}"
  local container_id
  container_id="$(
    docker run -d \
      --name "${container_name}" \
      --gpus "device=${gpu}" \
      "${COMMON_DOCKER_ARGS[@]}" \
      "${IMAGE}" \
      python examples/multi_task/mtsac_mt50.py \
        "${BASE_ARGS[@]}" \
        --seed "${seed}" \
        --run-name "${run_name}" \
        "$@"
  )"
  echo "${gpu},${seed},${variant},${run_name},${container_name},docker logs -f ${container_name}" >> "${RUN_INDEX}"
  echo "Launched ${run_name} on GPU ${gpu}: ${container_name} (${container_id:0:12})"
}

launch_run 0 1 clean "mt50_s1_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 1 2 clean "mt50_s2_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 2 3 clean "mt50_s3_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 3 4 clean "mt50_s4_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"

launch_run 4 1 baseline "mt50_s1_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 5 2 baseline "mt50_s2_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 6 3 baseline "mt50_s3_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 7 4 baseline "mt50_s4_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none

echo ""
echo "Launched Docker MT50 runs."
echo "Project: ${PROJECT}"
echo "Run index: ${RUN_INDEX}"
