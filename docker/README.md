# Docker workflow for multi-server experiments

This image is meant to make both servers run the same Python/JAX/MetaWorld stack.
The repo is mounted into the container at runtime, so code edits can be synced
without rebuilding unless `pyproject.toml` or `uv.lock` changes.

## Server prerequisites

- Docker Engine
- NVIDIA driver
- NVIDIA Container Toolkit, so `docker run --gpus all ...` works
- W&B credentials either in `~/.netrc` or `WANDB_API_KEY`

## Build

```bash
cd /home/mlic/metaworld-algorithms-clean
scripts/docker_build.sh
```

The default image tag is `metaworld-algorithms:cuda12`.

## Sanity check

```bash
scripts/docker_run.sh python - <<'PY'
import jax
import mujoco
print(jax.devices())
print("mujoco ok", mujoco.__version__)
PY
```

## Run one command

```bash
GPU=0 scripts/docker_run.sh python examples/multi_task/mtsac_mt50.py \
  --track \
  --wandb-project mt50_clean_critic_dominance_week0508 \
  --wandb-entity famouskawon \
  --seed 1 \
  --run-name docker_smoke_mt50_seed1 \
  --total-steps 100000 \
  --critic-scale-method none
```

## Launch the current 8-GPU MT50 suite

This starts one detached container per GPU. Check logs with `docker logs -f`.

```bash
scripts/docker_launch_mt50_100m_soft_clean_vs_baseline_8gpu_week0509.sh
cat run_logs_mt50_100m_soft_clean_vs_baseline_week0509_docker/mt50_100m_soft_clean_vs_baseline_8gpu_docker_runs.csv
```

## Sync to the second server

```bash
scripts/docker_sync_to_server.sh user@server /path/to/metaworld-algorithms-clean
ssh user@server 'cd /path/to/metaworld-algorithms-clean && scripts/docker_build.sh'
```

Then launch experiments on the remote server with the same scripts.

## Operational notes

- Do not run the non-Docker `launch_*.sh` scripts inside a short-lived
  container. They start background jobs and the container may exit.
- Use the Docker launch script for multi-run experiments, or run one foreground
  experiment per container through `scripts/docker_run.sh`.
- If only the code changed, sync the repo and rerun; rebuilding is only needed
  when dependencies or the Dockerfile changed.
