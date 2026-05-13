#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="${WANDB_PROJECT:-mt10_clean_critic_dominance_week0506}"
ENTITY="${WANDB_ENTITY:-famouskawon}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/run_results/clean_critic_dominance_week0506}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/run_logs_clean_critic_dominance_week0506}"
PYTHON_BIN="${PYTHON_BIN:-/home/mlic/kawon/260316_ulmtrl_sched_unlearning/metaworld-algorithms/.venv/bin/python}"

GPU="${GPU:-5}"
SEED="${SEED:-3}"
TOTAL_STEPS="${TOTAL_STEPS:-20000000}"
EVAL_FREQ="${EVAL_FREQ:-400}"
BUFFER_SIZE="${BUFFER_SIZE:-10000000}"
BATCH_SIZE="${BATCH_SIZE:-1000}"
WARMSTART_STEPS="${WARMSTART_STEPS:-4000}"
MEM_FRACTION="${XLA_MEM_FRACTION:-0.10}"

RUN_NAME="${RUN_NAME:-s${SEED}_clean_sharedunitgrad_xtdcvtraj_b2_criticdrop_b0p25}"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

(
  cd "${ROOT_DIR}"
  setsid env -u LD_LIBRARY_PATH \
    CUDA_VISIBLE_DEVICES="${GPU}" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION}" \
    PYTHONPATH="${ROOT_DIR}" \
    stdbuf -oL -eL "${PYTHON_BIN}" examples/multi_task/mtsac_mt10.py \
      --track \
      --wandb-project "${PROJECT}" \
      --wandb-entity "${ENTITY}" \
      --total-steps "${TOTAL_STEPS}" \
      --evaluation-frequency "${EVAL_FREQ}" \
      --buffer-size "${BUFFER_SIZE}" \
      --batch-size "${BATCH_SIZE}" \
      --warmstart-steps "${WARMSTART_STEPS}" \
      --data-dir "${RUN_DIR}" \
      --seed "${SEED}" \
      --run-name "${RUN_NAME}" \
      --critic-scale-method shared_ema_unitgrad \
      --xtd-predictor-enabled \
      --xtd-predictor-mode pos \
      --xtd-predictor-expectile 0.75 \
      --xtd-predictor-ema-tau 0.99 \
      --xtd-predictor-warmup-steps 50000 \
      --xtd-probe-enabled \
      --xtd-probe-batch-size 4000 \
      --xtd-activity-score-mode positive_ratio \
      --trajectory-return-sampling-enabled \
      --trajectory-return-adaptive-mix-enabled \
      --trajectory-return-sampling-warmup-steps 200000 \
      --trajectory-return-weight-beta 2.0 \
      --trajectory-return-min-score 1e-2 \
      --trajectory-return-candidate-size 8192 \
      --task-dropout-enabled \
      --task-dropout-location hidden \
      --no-task-dropout-actor-enabled \
      --task-dropout-critic-enabled \
      --task-dropout-actor-base-rate 0.0 \
      --task-dropout-critic-base-rate 0.25 \
      --task-dropout-max-rate 0.5 \
      >"${LOG_FILE}" 2>&1 < /dev/null &
  PID="$!"
  echo "gpu,seed,run_name,pid,log_file" > "${LOG_DIR}/clean_gpu5_runs.csv"
  echo "${GPU},${SEED},${RUN_NAME},${PID},${LOG_FILE}" >> "${LOG_DIR}/clean_gpu5_runs.csv"
  echo "Launched ${RUN_NAME} on GPU ${GPU} (PID ${PID})"
  echo "Project: ${PROJECT}"
  echo "Log: ${LOG_FILE}"
)
