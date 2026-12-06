# Environment variables, ports and resources

Everything below is read at run time. Nothing needs to be set for a default Slurm run on Wahab except `SIF` (path to the SIF) in the batch scripts.

## Ray node wrapper (`/opt/hpc/bin/ray_node.sh head|worker`)

| Variable | Default | Meaning |
|---|---|---|
| `RAY_HEAD_IP` | required | IP address of the head node |
| `NUM_CPUS` | `SLURM_CPUS_PER_TASK`, then `SLURM_CPUS_ON_NODE`, then `nproc` | CPUs declared to Ray (`--num-cpus`) |
| `NUM_GPUS` | `SLURM_GPUS_ON_NODE`, then count from `nvidia-smi -L` | GPUs declared to Ray (`--num-gpus`) |
| `RAY_MEMORY_BYTES` | `SLURM_MEM_PER_NODE` (MB) if above 0, else Ray auto-detects | Memory declared to Ray (`--memory`) |
| `RAY_TMPDIR` | `${TMPDIR:-/tmp}/ray_<jobid>` | Ray `--temp-dir`: sockets, logs, object spilling. Keep it short and node-local |
| `XDG_CACHE_HOME` | `${TMPDIR:-/tmp}/cache_<jobid>` | Cache root (the image's root filesystem is read-only) |
| `HF_HOME` | existing value, else `${XDG_CACHE_HOME:-$HOME/.cache}/huggingface` (resolved before `XDG_CACHE_HOME` is redirected) | Hugging Face cache and login token; keeps the gated base model and token found |
| `HF_TOKEN` | not set; or the token saved under `$HF_HOME` | Hugging Face access token for the gated Llama model (see README, "Model access"). Never baked into the image |
| `TRITON_CACHE_DIR` | `$XDG_CACHE_HOME/triton` | Triton compile cache |
| `RAY` | `/opt/venvs/train/bin/ray` | Ray executable |

## Ports (per job; `J` is `SLURM_JOB_ID`)

Hosts use host networking under Apptainer, so these must be free on every node of the job. Each is derived from the job ID so two jobs on one node do not collide, and each can be set explicitly.

| Purpose | Default | Override |
|---|---|---|
| GCS / head port | 20000 + J mod 20000 | `RAY_PORT` |
| Dashboard | 40000 + J mod 20000 | `RAY_DASHBOARD_PORT` |
| Worker ports (100 per job) | 10000 + (J mod 100) x 100, +99 | `RAY_MIN_WORKER_PORT`, `RAY_MAX_WORKER_PORT` |
| Ray Client server (head) | 60000 + J mod 2000 | `RAY_CLIENT_PORT` |
| Prometheus metrics export | 62000 + J mod 3000 | `RAY_METRICS_PORT` |
| Object manager, node manager | chosen by Ray | not set |

## Shared memory and scratch space

- Ray's object store uses `/dev/shm`. Apptainer shares the host's, which is normally large. With Docker run with `--shm-size` of at least 8g. The wrapper prints the size it sees.
- Spilling and logs go to `RAY_TMPDIR`. The image's root filesystem is read-only under Apptainer, so all writes go to `$TMPDIR`, `$HOME` or a bind-mounted path.

## Application (read by `src/`)

| Variable | Used by | Meaning |
|---|---|---|
| `RUN_T0` | `src/train/launch.py` | Start timestamp of the run (set by the batch script) |
| `SLURM_CPUS_PER_TASK` | `src/train/launch.py` | CPUs per node, split evenly across the node's LoRA workers |
| `SLURM_PROCID`, `SLURM_NTASKS` | generation and judge replicas | Replica index and count; they pick the data shard |
| `SLURM_JOB_ID` | replicas | Server ports and node-local cache directories |
| `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT` | vLLM servers | Set by each replica to its own node-local directory |
| `CUDA_VISIBLE_DEVICES` | Slurm | Read only for logging |

## Batch scripts (host side)

| Variable | Meaning |
|---|---|
| `SIF` | Path to the SIF (default `$HOME/sif/hpc.sif`) |
| `GPUS`, `N_EXAMPLES`, `RUN_ID` | Set by `slurm/submit_lora.sh` |

## Mounts

Input data, model weights, results and the Hugging Face cache are mounted at run time and are not in the image. Under Apptainer the working directory is bound automatically, so run from the repo root.

## Tuning knobs (command-line arguments)

LoRA (`src/train/launch.py`): `--per_device_batch` (default 1), `--grad_accum` (default 8), `--cpus_per_worker` (default: node CPUs divided by workers per node), `--gpus`, `--n_examples`. Generation: client concurrency (192). Judging: client concurrency (64). See `DECISIONS.md` D27, D35 and D42.
