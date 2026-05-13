# syntax=docker/dockerfile:1.7

FROM python:3.12-slim-bookworm

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USER_NAME=runner

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/opt/venv/bin:/root/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/metaworld-algorithms \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    git \
    libegl1 \
    libgl1 \
    libgles2 \
    libglfw3 \
    libglib2.0-0 \
    libglvnd0 \
    libice6 \
    libosmesa6 \
    libsm6 \
    libstdc++6 \
    libx11-6 \
    libxcursor1 \
    libxext6 \
    libxi6 \
    libxinerama1 \
    libxrandr2 \
    libxrender1 \
    pkg-config \
    rsync \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /workspace/metaworld-algorithms

COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --frozen --extra cuda12 --no-dev --no-install-project

COPY metaworld_algorithms ./metaworld_algorithms
COPY examples ./examples
COPY tests ./tests
COPY scripts ./scripts

RUN uv sync --frozen --extra cuda12 --no-dev \
    && if ! getent group "${GROUP_ID}" >/dev/null; then groupadd --gid "${GROUP_ID}" "${USER_NAME}"; fi \
    && if ! id -u "${USER_NAME}" >/dev/null 2>&1; then useradd --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home --shell /bin/bash "${USER_NAME}"; fi \
    && mkdir -p /workspace/metaworld-algorithms/run_results /workspace/metaworld-algorithms/run_logs /home/"${USER_NAME}"/.cache \
    && chown -R "${USER_ID}:${GROUP_ID}" /workspace /opt/venv /home/"${USER_NAME}"

USER ${USER_NAME}
ENV HOME=/home/${USER_NAME} \
    WANDB_DIR=/workspace/metaworld-algorithms/run_results

CMD ["bash"]
