# Kit-less Isaac Lab 3.0 (Newton backend) on CPU with the mahjong tasks installed,
# for linux/arm64 hosts without CUDA. Self-contained: build from the repository root, so
# Isaac Lab's CLI runs the tasks directly from the mounted checkout:
#
#   docker build -t mahjong-newton-cpu -f docker/Dockerfile .
#   docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro mahjong-newton-cpu \
#     isaaclab zero_agent --task <id> --num_envs 1 --device cpu --viz viser \
#     presets=newton_mjwarp,newton_renderer
FROM ubuntu:24.04

# The v3.0.0 tag's commit, the same one cloud/skypilot/isaaclab/lab.yaml pins, so the
# light box tasks run unchanged here and on the cloud. A tag or branch also works.
ARG ISAACLAB_REF=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
ARG ISAACLAB_EXTRAS="--extra importers --extra tetrahedralization"

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_CACHE_DIR=/root/.cache/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential cmake \
        libgl1 libegl1 libglib2.0-0 libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /usr/local/bin/

WORKDIR /opt/IsaacLab
RUN git init -q . \
    && git remote add origin https://github.com/isaac-sim/IsaacLab.git \
    && git fetch -q --depth 1 origin "${ISAACLAB_REF}" \
    && git checkout -q FETCH_HEAD

# Upstream routes linux/aarch64 torch to the cu130 index. There is no CUDA on this
# host, so point it at the CPU-only index instead to avoid pulling CUDA wheels.
RUN sed -i 's#"https://download.pytorch.org/whl/cu130"#"https://download.pytorch.org/whl/cpu"#' pyproject.toml

RUN --mount=type=cache,target=/root/.cache/uv uv sync ${ISAACLAB_EXTRAS}

# Browser-based viewer, reachable from the host through a published port. The
# Newton pin follows whatever version the checked-out ref resolved.
RUN --mount=type=cache,target=/root/.cache/uv \
    newton_version="$(uv pip show newton | awk '/^Version:/ {print $2}')" \
    && uv pip install "viser>=1.0.16" "newton[examples]==${newton_version}"
EXPOSE 8080

# Editable, so the .pth points at /workspace/src, which the run-time mount
# replaces. Source changes need no rebuild; package metadata and image changes do.
COPY pyproject.toml README.md /workspace/
COPY src /workspace/src
RUN uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e /workspace

COPY docker/sitecustomize.py /opt/mahjong-viser/
ENV PATH=/opt/IsaacLab/.venv/bin:$PATH \
    PYTHONPATH=/opt/mahjong-viser
WORKDIR /workspace
CMD ["isaaclab", "list_envs"]
