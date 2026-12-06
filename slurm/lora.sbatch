#!/bin/bash
#SBATCH -A odu
#SBATCH -p gpu
#SBATCH --ntasks-per-node=1
#SBATCH -t 05:00:00

# Stage 1: start a Ray cluster inside the container, then run the LoRA driver.
# Submit with slurm/submit_lora.sh, which sets nodes, GPUs and the variables
# GPUS, N_EXAMPLES and RUN_ID.

set -uo pipefail
export RUN_T0=$(date +%s.%N)

SIF=${SIF:-$HOME/sif/hpc.sif}
PY=/opt/venvs/train/bin/python
CTR="apptainer exec --nv $SIF"

cd "$SLURM_SUBMIT_DIR"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
HEAD=${NODES[0]}
HEAD_IP=$(getent ahostsv4 "$HEAD" | awk 'NR==1{print $1}')
PORT=$((20000 + SLURM_JOB_ID % 20000))
DASH=$((40000 + SLURM_JOB_ID % 20000))
MINW=$((10000 + (SLURM_JOB_ID % 100) * 100))
MAXW=$((MINW + 99))
GPN=$(( GPUS < 4 ? GPUS : 4 ))

export RAY_HEAD_IP=$HEAD_IP RAY_PORT=$PORT RAY_DASHBOARD_PORT=$DASH
export RAY_MIN_WORKER_PORT=$MINW RAY_MAX_WORKER_PORT=$MAXW NUM_GPUS=$GPN
NODE=container/bin/ray_node.sh

trap 'kill $(jobs -p) 2>/dev/null' EXIT

srun --overlap -N1 -n1 -w "$HEAD" --gres=gpu:$GPN $CTR $NODE head &

for node in "${NODES[@]:1}"; do
  srun --overlap -N1 -n1 -w "$node" --gres=gpu:$GPN $CTR $NODE worker &
done

srun --overlap -N1 -n1 -w "$HEAD" --gres=none apptainer exec "$SIF" \
    $PY -m src.common.ray_wait --address="$HEAD_IP:$PORT" \
    --gpus=$GPUS --timeout=300 || exit 1

srun --overlap -N1 -n1 -w "$HEAD" --gres=none apptainer exec "$SIF" \
    $PY -m src.train.launch --ray_address="$HEAD_IP:$PORT" \
    --gpus=$GPUS --n_examples=$N_EXAMPLES --run_id=$RUN_ID
exit $?
