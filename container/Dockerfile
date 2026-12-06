# Hybrid-parallel dental hygiene pipeline: one image, two virtualenvs.
#   /opt/venvs/train : Stage 1 LoRA fine-tuning (Ray Train, PEFT, TRL)
#   /opt/venvs/serve : Stages 2-3 serving and judging (vLLM)
# Neither venv is on PATH: every script calls its interpreter explicitly,
# e.g. /opt/venvs/train/bin/python, so there is never doubt about which
# environment is running.
#
# Build from the repo root (see README.md):
#   docker build -f container/Dockerfile --target release -t <registry>/hpc-ray-pipeline:<version> \
#       --build-arg VERSION=<version> --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) \
#       --build-arg BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) .
# Targets: dev (code bind-mounted at run time) and release (code baked in, the default).

FROM python:3.12-slim-bookworm AS dev

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# --- System packages ------------------------------------------------------
# build-essential : Triton and torch.compile compile small C stubs at run time
# libgomp1        : OpenMP runtime used by PyTorch CPU code
# libnuma1        : NUMA library used by several CUDA/NCCL components
# libibverbs1, ibverbs-providers, librdmacm1 : InfiniBand user-space libraries,
#                   so NCCL can use the cluster's InfiniBand network instead of
#                   falling back to TCP sockets (proposal: multi-node runs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl \
        libgomp1 libnuma1 \
        libibverbs1 ibverbs-providers librdmacm1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venvs/train && python -m venv /opt/venvs/serve

# --- Training environment (Stage 1) ---------------------------------------
COPY container/requirements-train.txt container/constraints-train.txt /tmp/build/
RUN /opt/venvs/train/bin/pip install \
        -r /tmp/build/requirements-train.txt \
        -c /tmp/build/constraints-train.txt \
        --extra-index-url https://download.pytorch.org/whl/cu124

# --- Serving environment (Stages 2-3) -------------------------------------
# Step 1: install vLLM. This pulls its own default torch (a CUDA 13 build).
# constraints-serve.txt deliberately EXCLUDES numpy and every torch/CUDA-owned
# package (nvidia-*, cuda-*, triton, nccl4py): those pins come from the final
# env AFTER step 2 below, and conflict with the default torch pulled here.
COPY container/requirements-serve.txt container/constraints-serve.txt /tmp/build/
RUN /opt/venvs/serve/bin/pip install \
        -r /tmp/build/requirements-serve.txt \
        -c /tmp/build/constraints-serve.txt

# Step 2: replace torch with the cu126 builds so V100 (sm_70) kernels exist.
# All three must be replaced together, or torchvision's CUDA check fails.
RUN /opt/venvs/serve/bin/pip install --force-reinstall \
        "torch==2.13.0+cu126" "torchvision==0.28.0+cu126" "torchaudio==2.11.0+cu126" \
        --extra-index-url https://download.pytorch.org/whl/cu126

# Informational only (does not fail the build): lists any dependency
# metadata that the torch swap left inconsistent.
RUN /opt/venvs/serve/bin/pip check || true

# --- Build-time checks (no GPU on the build machine) ------------------------
# Fail the build if package versions drifted or the torch binaries were not
# compiled for V100 (sm_70). The real GPU test runs later, on Wahab:
#   apptainer exec --nv hpc.sif /opt/venvs/serve/bin/python /opt/verify_env.py serve --gpu
COPY container/verify_env.py /opt/verify_env.py
RUN /opt/venvs/train/bin/python /opt/verify_env.py train
RUN /opt/venvs/serve/bin/python /opt/verify_env.py serve

RUN rm -rf /tmp/build

COPY container/bin /opt/hpc/bin
COPY container/validate_ray.py container/test_readonly.sh /opt/hpc/
COPY container/ENVIRONMENT.md /usr/share/doc/hpc-ray-pipeline/ENVIRONMENT.md
COPY experiments/nccl_check.py /opt/hpc/nccl_check.py
RUN sed -i 's/\r$//' /opt/hpc/bin/* /opt/hpc/*.sh /opt/hpc/*.py && chmod +x /opt/hpc/bin/* /opt/hpc/*.sh

RUN D=/usr/share/doc/hpc-ray-pipeline \
 && /opt/venvs/train/bin/pip freeze > $D/packages-train.txt \
 && /opt/venvs/serve/bin/pip freeze > $D/packages-serve.txt \
 && dpkg-query -W -f='${binary:Package} ${Version}\n' > $D/packages-apt.txt \
 && python -m venv /tmp/lic && /tmp/lic/bin/pip install pip-licenses \
 && (/tmp/lic/bin/pip-licenses --python /opt/venvs/train/bin/python --format=csv --with-urls --output-file=$D/licenses-train.csv \
     && /tmp/lic/bin/pip-licenses --python /opt/venvs/serve/bin/python --format=csv --with-urls --output-file=$D/licenses-serve.csv \
     || echo "license listing failed" > $D/licenses-FAILED.txt) \
 && rm -rf /tmp/lic

RUN useradd --uid 1000 --create-home --shell /bin/bash hpc

ARG VERSION=dev
ARG GIT_COMMIT=unknown
ARG BUILD_DATE=unknown
ARG LICENSE_ID=NOASSERTION

LABEL org.opencontainers.image.title="hpc-ray-pipeline" \
      org.opencontainers.image.description="LoRA (Ray Train) + vLLM generation + two-judge panel, V100/Wahab" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.licenses="${LICENSE_ID}" \
      org.opencontainers.image.base.name="python:3.12-slim-bookworm" \
      ai.hpc.arch="amd64 (x86-64), built from pip wheels, no -march=native" \
      ai.hpc.python.version="3.12" \
      ai.hpc.ray.version="2.58.0" \
      ai.hpc.cuda.train="12.4 (torch 2.4.1+cu124, NCCL 2.20.5)" \
      ai.hpc.cuda.serve="12.6 (torch 2.13.0+cu126, vLLM 0.30.0)" \
      ai.hpc.cuda.min-driver="525.60.13 (CUDA 12.x minor-version compatibility); driver comes from the host via --nv" \
      ai.hpc.mpi="none (Ray; no MPI in the image)"

ENV PATH=/opt/hpc/bin:$PATH \
    HOME=/home/hpc

WORKDIR /workspace
USER hpc

FROM dev AS release
USER root
COPY src /workspace/src
COPY configs /workspace/configs
COPY slurm /workspace/slurm
COPY experiments /workspace/experiments
COPY container /workspace/container
COPY README.md DECISIONS.md PROPOSAL.md /workspace/
USER hpc
