# Container

One image, two virtualenvs (see `Dockerfile` header). **To run and check the container step by step, see `RUN_GUIDE.md`.** Status: updated for the container guidelines and validated on Wahab on 2026-12-06 (checks in `RUN_GUIDE.md`).

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Build recipe |
| `requirements-train.txt` / `requirements-serve.txt` | Direct dependencies, versions from the validated Wahab envs |
| `constraints-train.txt` / `constraints-serve.txt` | Every `==` pin from those envs, applied with `pip -c` so transitive packages keep validated versions |

## Regenerating the constraints files

From `pip freeze` output of the validated envs (conda-built `@ file://` lines are dropped; those packages are resolved by pip normally). The serve constraints also drop numpy and all torch/CUDA-owned packages, because the validated env's numpy 2.5.2 contradicts numba/mistral-common metadata and its CUDA pins belong to the post-swap torch (see DECISIONS.md D17):

```
grep -v ' @ ' freeze_train.txt | grep '==' | sort > container/constraints-train.txt
grep -v ' @ ' freeze_vllm.txt  | grep '==' | grep -v -E '^(torch|torchvision|torchaudio|numpy|cuda-bindings|cuda-python|cuda-core|cuda-pathfinder|cuda-toolkit|cuda-tile|triton|nccl4py)==|^nvidia-' | sort > container/constraints-serve.txt
```

## Build and push (on the PC)

Two targets: `dev` (code bind-mounted at run time) and `release` (code baked in; the default).

```
V=0.2
docker build -f container/Dockerfile --target release -t <registry>/hpc-ray-pipeline:$V \
    --build-arg VERSION=$V --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) \
    --build-arg BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) --build-arg LICENSE_ID=<SPDX id> .
docker push <registry>/hpc-ray-pipeline:$V
container/make_sbom.sh <registry>/hpc-ray-pipeline:$V
```

`docker buildx build --sbom=true --provenance=true --push ...` attaches an SBOM to the registry image as well.

## Use on Wahab

```
apptainer pull hpc.sif docker://<registry>/hpc-ray-pipeline:0.2
A="-A odu -p timed-gpu --gres=gpu:1 -c 4 -t 10"
srun $A apptainer exec --nv hpc.sif /opt/venvs/train/bin/python /opt/verify_env.py train --gpu
srun $A apptainer exec --nv hpc.sif /opt/venvs/serve/bin/python /opt/verify_env.py serve --gpu
```

## Model access (Hugging Face)

The image does not contain the base model or any credentials. The LoRA step downloads `meta-llama/Llama-3.1-8B-Instruct`, a gated model, so you need an approved Hugging Face account and an access token.

1. **Get access to the model.** Create or sign in to a free account at huggingface.co, open https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct, and accept Meta's license form. Approval can take from a few minutes to a few hours. The page shows "You have been granted access" once it is approved.
2. **Create a token.** Go to https://huggingface.co/settings/tokens, choose "Create new token", and give it the "Read" type. If you use a fine-grained token, tick "Read access to contents of all public gated repos you can access". Copy the token, which starts with `hf_`, because it is shown once.
3. **Log in on the cluster.** The token is stored in your home directory and is picked up by every job:
   ```
   apptainer exec ~/sif/hpc.sif /opt/venvs/train/bin/python -c "from huggingface_hub import login; login(input('token: '))"
   ```
   Alternatively, `export HF_TOKEN=hf_...` in your shell before running `slurm/submit_lora.sh`. Jobs inherit it. Do not write the token into a script, the image, or the repository.
4. **Download the model once, on a login node.** This avoids eight workers downloading the same 16 GB at the same time:
   ```
   apptainer exec ~/sif/hpc.sif /opt/venvs/train/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('meta-llama/Llama-3.1-8B-Instruct')"
   ```
   The files go to `$HF_HOME`, which defaults to `~/.cache/huggingface` (about 16 GB). To keep them elsewhere, `export HF_HOME=/path/with/space` before steps 3 and 4 and before submitting jobs.

If a job fails with `401 ... gated repo`, the token is missing or the access request has not been approved yet. `ray_node.sh` keeps `HF_HOME` pointing at your existing cache, so a token saved by step 3 is found by the Ray workers.

## Validation

| Check | How |
|---|---|
| Environment and V100 kernels | `verify_env.py` (above) |
| Ray cluster: resources, a task on every node, 512 MB object transfer between nodes | `sbatch slurm/validate_ray.sbatch` (2 nodes) |
| NCCL over InfiniBand, no TCP fallback | `sbatch slurm/nccl_check.sbatch` (a PyTorch all-reduce benchmark, `nccl_check.py`, stands in for `nccl-tests`) |
| Unprivileged, read-only root filesystem | `container/test_readonly.sh hpc.sif` on a GPU node |

## Guideline coverage

| Guideline item | Where |
|---|---|
| OCI image, converts to SIF | `Dockerfile`, `apptainer pull docker://` |
| Ray and Python version-locked, one image | `requirements-train.txt`, `constraints-train.txt`, labels `ai.hpc.ray.version`, `ai.hpc.python.version` |
| Dependencies baked in | Both virtualenvs in the image; `release` target adds the code |
| GPU stack, driver from host | CUDA wheels, NCCL 2.20.5, InfiniBand user-space libraries; `--nv` |
| Labels | OCI labels plus `ai.hpc.*` (Ray, Python, CUDA, architecture, minimum driver) |
| Entrypoint starts a Ray node, wrapper scripts | No `ENTRYPOINT`; `container/bin/ray_node.sh` |
| Explicit resources | `ray_node.sh` passes `--num-cpus`, `--num-gpus`, `--memory` from the Slurm allocation |
| Short per-job temp dir, ports, `/dev/shm` | `ray_node.sh`, `ENVIRONMENT.md` |
| Launch examples | `slurm/*.sbatch` (no Kubernetes or cloud target) |
| Environment variable list | `ENVIRONMENT.md` (also in the image under `/usr/share/doc/hpc-ray-pipeline/`) |
| SBOM, licenses | `make_sbom.sh` (syft), in-image package lists and license CSVs under `/usr/share/doc/hpc-ray-pipeline/` |
| Non-root, read-only root | `USER hpc` (uid 1000); `test_readonly.sh` |
| Dashboard and metrics | `ray[default]`; metrics export port documented |
| Not in the image | GPU driver, Slurm, data, results, credentials, sshd |

Known deviations: `nccl-tests` is replaced by a PyTorch all-reduce benchmark (building `nccl-tests` needs the CUDA toolkit, which the image deliberately leaves out). The image is amd64 only (V100 hosts) and a single-stage build, because the Triton and `torch.compile` stubs need a C compiler at run time. Image size is about 8.8 GB as a SIF.
