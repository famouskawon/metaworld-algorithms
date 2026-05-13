#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="${WANDB_PROJECT:-mt50_clean_critic_dominance_week0508}"
ENTITY="${WANDB_ENTITY:-famouskawon}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/run_results/mt50_100m_soft_clean_vs_baseline_week0509}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/run_logs_mt50_100m_soft_clean_vs_baseline_week0509}"
PYTHON_BIN="${PYTHON_BIN:-/home/mlic/kawon/260316_ulmtrl_sched_unlearning/metaworld-algorithms/.venv/bin/python}"

TOTAL_STEPS="${TOTAL_STEPS:-100000000}"
EVAL_FREQ="${EVAL_FREQ:-400}"
BUFFER_SIZE="${BUFFER_SIZE:-1000000}"
BATCH_SIZE="${BATCH_SIZE:-1250}"
WARMSTART_STEPS="${WARMSTART_STEPS:-50000}"
MEM_FRACTION="${XLA_MEM_FRACTION:-0.10}"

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
  --data-dir "${RUN_DIR}"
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

RUN_INDEX="${LOG_DIR}/mt50_100m_soft_clean_vs_baseline_8gpu_runs.csv"
{
  echo "gpu,seed,variant,run_name,pid,log_file"
} > "${RUN_INDEX}"

launch_run() {
  local gpu="$1"
  local seed="$2"
  local variant="$3"
  local run_name="$4"
  shift 4
  local log_file="${LOG_DIR}/${run_name}.log"
  (
    cd "${ROOT_DIR}"
    setsid env -u LD_LIBRARY_PATH \
      CUDA_VISIBLE_DEVICES="${gpu}" \
      XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION}" \
      PYTHONPATH="${ROOT_DIR}" \
      stdbuf -oL -eL "${PYTHON_BIN}" examples/multi_task/mtsac_mt50.py \
        "${BASE_ARGS[@]}" \
        --seed "${seed}" \
        --run-name "${run_name}" \
        "$@" \
        >"${log_file}" 2>&1 < /dev/null &
    echo "${gpu},${seed},${variant},${run_name},$!,${log_file}" >> "${RUN_INDEX}"
    echo "Launched ${run_name} on GPU ${gpu} (PID $!)"
  )
}

# GPUs 0-3: MT50-scaled paper candidate with delayed/soft interventions.
launch_run 0 1 clean "mt50_s1_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 1 2 clean "mt50_s2_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 2 3 clean "mt50_s3_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"
launch_run 3 4 clean "mt50_s4_clean100m_sug_xtdcvtraj_b1_critdrop_b0p10_wu5m_ramp5m" \
  "${CLEAN_METHOD_ARGS[@]}"

# GPUs 4-7: same-budget MTSAC baseline.
launch_run 4 1 baseline "mt50_s1_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 5 2 baseline "mt50_s2_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 6 3 baseline "mt50_s3_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none
launch_run 7 4 baseline "mt50_s4_mtsac_baseline_100m_wu50k" \
  --critic-scale-method none

echo ""
echo "Launched MT50 100M soft clean-method vs baseline runs on 8 GPUs."
echo "Project: ${PROJECT}"
echo "Run index: ${RUN_INDEX}"
