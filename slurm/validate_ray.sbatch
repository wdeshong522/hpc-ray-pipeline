#!/bin/bash
#SBATCH -A odu
#SBATCH -p timed-gpu
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH -t 00:20:00

set -uo pipefail

SIF=${SIF:-$HOME/sif/hpc.sif}
PY=/opt/venvs/train/bin/python
CTR="apptainer exec --nv $SIF"
NODE=container/bin/ray_node.sh

cd "$SLURM_SUBMIT_DIR"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
HEAD=${NODES[0]}
export RAY_HEAD_IP=$(getent ahostsv4 "$HEAD" | awk 'NR==1{print $1}')
export NUM_GPUS=4
PORT=$((20000 + SLURM_JOB_ID % 20000))

trap 'kill $(jobs -p) 2>/dev/null' EXIT

srun --overlap -N1 -n1 -w "$HEAD" $CTR $NODE head &
for node in "${NODES[@]:1}"; do
  srun --overlap -N1 -n1 -w "$node" $CTR $NODE worker &
done

srun --overlap -N1 -n1 -w "$HEAD" --gres=none apptainer exec "$SIF" \
    $PY -m src.common.ray_wait --address="$RAY_HEAD_IP:$PORT" --gpus=$((4 * SLURM_NNODES)) --timeout=300 || exit 1

srun --overlap -N1 -n1 -w "$HEAD" --gres=none apptainer exec "$SIF" \
    $PY container/validate_ray.py --address="$RAY_HEAD_IP:$PORT" \
    --expect-nodes=$SLURM_NNODES --expect-gpus=$((4 * SLURM_NNODES)) --transfer-mb=512
exit $?
