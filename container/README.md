# Container

One image, two virtualenvs (see `Dockerfile` header). Status: updated for the container guidelines (Dec 2026); the new build steps below are untested until the first rebuild.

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
