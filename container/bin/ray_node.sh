#!/bin/bash
# Start one Ray node and stay in the foreground (--block).
#   ray_node.sh head                  start the head node
#   ray_node.sh worker                join the head at $RAY_HEAD_IP
# Resources come from the scheduler allocation. Every value below can be
# overridden by the environment variable named in ENVIRONMENT.md.
set -euo pipefail

ROLE=${1:?usage: ray_node.sh head|worker}
JOB=${SLURM_JOB_ID:-0}
RAY=${RAY:-/opt/venvs/train/bin/ray}

CPUS=${NUM_CPUS:-${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}}
GPUS=${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}}

HEAD_IP=${RAY_HEAD_IP:?set RAY_HEAD_IP}
PORT=${RAY_PORT:-$((20000 + JOB % 20000))}
DASH=${RAY_DASHBOARD_PORT:-$((40000 + JOB % 20000))}
MINW=${RAY_MIN_WORKER_PORT:-$((10000 + (JOB % 100) * 100))}
MAXW=${RAY_MAX_WORKER_PORT:-$((MINW + 99))}
CLIENT=${RAY_CLIENT_PORT:-$((60000 + JOB % 2000))}
METRICS=${RAY_METRICS_PORT:-$((62000 + JOB % 3000))}

BASE_TMP=${TMPDIR:-/tmp}
RAY_TMP=${RAY_TMPDIR:-$BASE_TMP/ray_$JOB}
mkdir -p "$RAY_TMP"
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$BASE_TMP/cache_$JOB}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}
mkdir -p "$XDG_CACHE_HOME"

MEM=()
if [ -n "${RAY_MEMORY_BYTES:-}" ]; then
    MEM=(--memory="$RAY_MEMORY_BYTES")
elif [ "${SLURM_MEM_PER_NODE:-0}" -gt 0 ] 2>/dev/null; then
    MEM=(--memory=$((SLURM_MEM_PER_NODE * 1024 * 1024)))
fi

SHM_KB=$(df -k /dev/shm | awk 'NR==2{print $2}')
echo "ray_node: role=$ROLE host=$(hostname) cpus=$CPUS gpus=$GPUS temp_dir=$RAY_TMP shm_mb=$((SHM_KB / 1024)) mem=${MEM[*]:-auto}" >&2

COMMON=(--num-cpus="$CPUS" --num-gpus="$GPUS" --temp-dir="$RAY_TMP"
        --min-worker-port="$MINW" --max-worker-port="$MAXW"
        --metrics-export-port="$METRICS" --disable-usage-stats --block)

if [ "$ROLE" = head ]; then
    exec "$RAY" start --head --node-ip-address="$HEAD_IP" --port="$PORT" \
        --dashboard-port="$DASH" --ray-client-server-port="$CLIENT" \
        "${COMMON[@]}" "${MEM[@]}"
elif [ "$ROLE" = worker ]; then
    exec "$RAY" start --address="$HEAD_IP:$PORT" "${COMMON[@]}" "${MEM[@]}"
else
    echo "unknown role: $ROLE" >&2
    exit 2
fi
