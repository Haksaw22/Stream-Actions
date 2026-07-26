# MC-0 base image: minerl 1.0 (VPT line) + MineStudio, headless GPU rendering.
#
# HONEST STATUS: written from the verified build plan, NOT yet built on a cluster.
# minerl 1.0 builds are famously fragile; expect to iterate. The version ARGs are
# the knobs to reconcile against MineStudio's documented environment at build time.
# Render MUST go through the GPU (vglrun) — verify with the MC-0 smoke check.
#
#   docker build -t vlm-mc:0 -f minecraft/Dockerfile .
#   docker run --gpus all -it vlm-mc:0 bash   # then run minecraft/smoke_check.sh

# A CUDA + OpenGL base. If GPU EGL rendering fails here, switch to a
# VirtualGL/EGL desktop base (ehfd/nvidia-egl-desktop, the MineDojo/egl-docker lineage).
ARG BASE=nvidia/cuda:11.8.0-devel-ubuntu20.04
FROM ${BASE}

ARG PYTHON_VERSION=3.10          # reconcile with MineStudio; raw OpenAI VPT code wants 3.9 + torch==1.9
ARG MINERL_REF=v1.0.2            # install from git, NOT PyPI (PyPI is the stale 0.4.4)
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

# --- system deps: JDK 8 EXACTLY (11/17 fail the Gradle/MCP-Reborn build), GL, xvfb, vgl ---
RUN apt-get update && apt-get install -y --no-install-recommends \
      openjdk-8-jdk-headless git curl wget build-essential \
      xvfb x11-utils mesa-utils libgl1-mesa-dev libosmesa6-dev \
      virtualgl python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64

# sanity: must report 1.8.x
RUN java -version 2>&1 | grep -q '1\.8\.' || (echo "JDK 8 required" && exit 1)

# --- python deps. torch first so minerl/minestudio resolve against it. ---
# NOTE: our vlm/ code is torch 2.x; if the raw OpenAI VPT agent (torch==1.9) is
# needed instead of MineStudio's reimplementation, build a SEPARATE py3.9 image.
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install "torch>=2.1" numpy tqdm

# minerl 1.0 from git (first install compiles the Java client via Gradle — slow, #1 failure point)
RUN python3 -m pip install "git+https://github.com/minerllabs/minerl@${MINERL_REF}"

# MineStudio (maintained minerl-1.0/VPT toolchain). Pin a release alongside MINERL_REF.
# RUN python3 -m pip install minestudio    # <-- confirm exact install per craftjarvis.github.io/MineStudio

WORKDIR /workspace
COPY . /workspace
RUN python3 -m pip install -e . || true   # vlm package (env-optional extras installed at run)

# headless display for the env; GPU rendering is via `vglrun <cmd>` at runtime.
ENV DISPLAY=:0
CMD ["bash"]
