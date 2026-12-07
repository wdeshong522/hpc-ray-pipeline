# Running and checking the container: step by step

This guide takes you from the files you were given to a verified, running container. Every step has the command, what you should see, and what to do if you don't. All commands were run on ODU Wahab (V100 GPUs, Slurm, Apptainer), and the expected output below was copied from those runs.

## What you were given

| Item | What it is |
|---|---|
| `hpc-ray-pipeline-0.2.tar` | The container image (Docker/OCI format, about 9 GB) |
| The GitHub repository | https://github.com/wdeshong522/hpc-ray-pipeline: the project code, including the `slurm/` job scripts, `container/`, and `data/` (about 10 MB of synthetic training data, no patient information) |
| `sbom/` | Software bill of materials (SPDX and CycloneDX JSON). A copy is also inside the image |

The image does **not** contain the GPU driver (it comes from the cluster), the Llama model, a Hugging Face token, or any results. Part B explains the model and token.

## What you need

- **Part A (check the container):** a Slurm cluster with NVIDIA GPUs and Apptainer. Tested on Wahab with V100 GPUs. The full check needs one 2-node job (4 GPUs per node). Everything runs on the cluster, and nothing needs Docker.
- **Part B only (pipeline stages and full pipeline):** a Hugging Face account with approved access to `meta-llama/Llama-3.1-8B-Instruct`, about 80 GB of free disk (three 16 GB models plus two 15 GB merged copies), `python3` available on the compute nodes (standard library only), and a CPU partition with 96 GB of memory for the merge. Allow about 3 hours including queue time.

In the commands below, `<ACCOUNT>` and `<PARTITION>` are your Slurm account and GPU partition. On Wahab they are `odu` and `timed-gpu`. Replace `<USER>` with your cluster username.

---

## Part A. Check the container on a GPU cluster (about 30 to 60 minutes including queue time)

**A1. Get the image and the code onto the cluster.**

Copy the image from your computer (it is too large for GitHub):
```
scp hpc-ray-pipeline-0.2.tar <USER>@<LOGIN-HOST>:~/
```
Then, on the cluster login node, download the code and data from GitHub:
```
cd ~
git clone https://github.com/wdeshong522/hpc-ray-pipeline.git
cd hpc-ray-pipeline
ls data | head -3
```
Expected: `git clone` ends with `Resolving deltas: 100%` (or similar) and creates the folder, and `ls data` lists files named like `dental_hygiene_domain1_batch1.jsonl` (and `README.md`).

The job scripts expect the image at `~/sif/hpc.sif` and the project at `~/hpc-ray-pipeline`, which is where these commands put them. Update later with `git pull`.

**A2. Convert the image to an Apptainer file.** On the cluster login node:
```
mkdir -p ~/sif
apptainer build ~/sif/hpc.sif docker-archive://$HOME/hpc-ray-pipeline-0.2.tar
```
This takes 1 to 1.5 hours and needs about 20 GB of free temporary space. If it fails for lack of space, run `export APPTAINER_TMPDIR=<a directory with space>` and repeat. Expected last line: `INFO:    Build complete: /home/<USER>/sif/hpc.sif`

Then check the image's labels and bundled files:
```
apptainer inspect --labels ~/sif/hpc.sif
apptainer exec ~/sif/hpc.sif ls /usr/share/doc/hpc-ray-pipeline /usr/share/doc/hpc-ray-pipeline/sbom /opt/hpc /opt/hpc/bin
```
Expected from the first command: a list of `key: value` lines that includes these entries (the commit and build date will differ):
```
ai.hpc.python.version: 3.12
ai.hpc.ray.version: 2.58.0
ai.hpc.cuda.train: 12.4 (torch 2.4.1+cu124, NCCL 2.20.5)
ai.hpc.cuda.serve: 12.6 (torch 2.13.0+cu126, vLLM 0.30.0)
org.opencontainers.image.licenses: MIT
org.opencontainers.image.version: 0.2
```
Expected from the second command: `ENVIRONMENT.md`, `licenses-serve.csv`, `licenses-train.csv`, `packages-apt.txt`, `packages-serve.txt`, `packages-train.txt` and `sbom`; then `sbom.cdx.json` and `sbom.spdx.json`; then in `/opt/hpc`: `bin`, `nccl_check.py`, `test_readonly.sh`, `validate_ray.py`; then in `/opt/hpc/bin`: `ray_node.sh`.

**A3. Prepare the project folder.**
```
cd ~/hpc-ray-pipeline
sed -i 's/\r$//' container/*.sh container/bin/*.sh slurm/*.sbatch slurm/*.sh
chmod +x container/*.sh container/bin/*.sh slurm/*.sh
```
These commands remove Windows line endings and set the execute permission, which can be lost in a repository that was edited on Windows. They print nothing.

Not on Wahab? Set your account and partitions in the job scripts (`<PARTITION>` is the GPU partition, `<CPU-PARTITION>` is a CPU partition used only by the merge step):
```
sed -i 's/-A odu/-A <ACCOUNT>/; s/-p timed-gpu/-p <PARTITION>/; s/-p gpu/-p <PARTITION>/; s/-p main/-p <CPU-PARTITION>/' slurm/*.sbatch
```

**A4. Check the software environments on a real GPU.** Set `A` once, then run both commands:
```
A="-A <ACCOUNT> -p <PARTITION> --gres=gpu:1 -c 4 -t 10"
srun $A apptainer exec --nv ~/sif/hpc.sif /opt/venvs/train/bin/python /opt/verify_env.py train --gpu
srun $A apptainer exec --nv ~/sif/hpc.sif /opt/venvs/serve/bin/python /opt/verify_env.py serve --gpu
```
Expected, first command (training environment):
```
torch          2.4.1+cu124
transformers   4.51.0
peft           0.14.0
trl            0.13.0
accelerate     1.2.1
bitsandbytes   0.50.2
ray            2.58.0
datasets       2.21.0
compiled CUDA arch flags: sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90
GPU 0: Tesla V100-SXM2-16GB, compute capability (7, 0)
torch.cuda.get_arch_list(): ['sm_50', 'sm_60', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']
GPU matmul ran (checksum -5.297e+03)
OK
```
Expected, second command (serving environment): the packages are `torch 2.13.0+cu126`, `torchvision 0.28.0+cu126`, `torchaudio 2.11.0+cu126`, `vllm 0.30.0`, `transformers 5.17.0`, then the same GPU lines, and `OK`.

Pass: both commands end with `OK`. The checksum number can differ on other hardware. If a check fails, the output ends with `FAILED:` and a line naming the package version or CUDA problem.

**A5. Check the container runs unprivileged with a read-only filesystem.**
```
srun -A <ACCOUNT> -p <PARTITION> --gres=gpu:1 -c 4 -t 15 container/test_readonly.sh ~/sif/hpc.sif
```
Expected: the two `verify_env` outputs above (each ending in `OK`), then these lines at the end:
```
ok: root filesystem is read-only
ok: mounted scratch is writable
uid inside: <number> (host: <same number>)
```
Pass: both `ok:` lines appear and the two uid numbers are equal and not 0. Lines starting with `WARNING: Overriding HOME` or `Error changing the container working directory` are harmless.

**A6. Check that a Ray cluster forms across two nodes.** This submits a 2-node job (4 GPUs and 32 CPUs per node):
```
sbatch slurm/validate_ray.sbatch
```
It prints `Submitted batch job <ID>`. When the job finishes (about 1 to 2 minutes after it starts), read its output:
```
tail -30 slurm-<ID>.out
```
Expected, near the top: one `ray_node:` line per node:
```
ray_node: role=head host=<node1> cpus=32 gpus=4 temp_dir=/tmp/ray_<ID> shm_mb=<number> mem=auto
ray_node: role=worker host=<node2> cpus=32 gpus=4 temp_dir=/tmp/ray_<ID> shm_mb=<number> mem=auto
```
Expected, at the end:
```
cluster: 2 nodes, resources {... 'CPU': 64.0, ... 'GPU': 8.0, ...}
task on <node1>: sum=499999500000
task on <node2>: sum=499999500000
object transfer <node1> -> <node2>: 512 MB in <about 1> s (<about 0.8> GB/s incl. scheduling), checksum 134217728.0
object transfer <node2> -> <node1>: 512 MB in <about 1> s (<about 0.8> GB/s incl. scheduling), checksum 134217728.0
PASS
```
Pass: the last result line is `PASS`, both sums are `499999500000`, and both checksums are `134217728.0`. The lines `srun: forcing job termination` after `PASS` are the normal shutdown of the Ray nodes.

If the job shows `FATAL: permission denied`, or has not printed the `ray_node:` lines within 2 minutes of starting, run `scancel <ID>` and see the troubleshooting table below.

**A7. Check the training data (no GPU needed).**
```
cd ~/hpc-ray-pipeline
apptainer exec ~/sif/hpc.sif /opt/venvs/train/bin/python -m src.train.data data
```
Expected last line: `good=4000 problems=5 unique_good=4000`. The five problems are known malformed lines in the data and are skipped on purpose.

---

## Part B. Run each pipeline stage, then the whole pipeline

The pipeline has four stages: LoRA fine-tuning, merging the adapter into the base model, generating responses with the merged model, and judging those responses with two other models. B3 to B7 run each stage on a small input, and each stage feeds the next. B8 then runs all four stages together in one job. Only B8 is needed to prove the whole pipeline works, but B3 to B7 show which stage is at fault if something fails. All sizes below are small on purpose.

Skip Part B if you can only check the container itself.

**B1. Get access to the models and a token.**
1. Sign in at https://huggingface.co (a free account is enough).
2. Open https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct and accept the license form. Approval takes a few minutes to a few hours.
3. Go to https://huggingface.co/settings/tokens and create a token of type "Read". Copy the token, which starts with `hf_`.

The two judge models (`Qwen/Qwen3-8B` and `ibm-granite/granite-4.1-8b`) are downloaded in B2 with the same token.

**B2. Download the three models once.** On a login node, in `~/hpc-ray-pipeline`:
```
cd ~/hpc-ray-pipeline
export HF_TOKEN=hf_<your token>
PY="apptainer exec $HOME/sif/hpc.sif /opt/venvs/train/bin/python"
$PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('meta-llama/Llama-3.1-8B-Instruct'))"
export QWEN_DIR=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B'))" | tail -1)
export GRANITE_DIR=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('ibm-granite/granite-4.1-8b'))" | tail -1)
echo $QWEN_DIR $GRANITE_DIR
```
Each download is about 16 GB and is stored in `~/.cache/huggingface` (set `HF_HOME` first to keep it elsewhere). Expected: progress bars, then a path ending in `snapshots/<long hash>` for each model, and the final `echo` prints two such paths. A `401` or "gated repo" error means the Llama access request is not yet approved or the token is wrong.

Keep `HF_TOKEN`, `QWEN_DIR` and `GRANITE_DIR` exported in the shell you use for the rest of Part B. If you open a new shell, set them again, with the same two `snapshot_download` commands (they find the files already downloaded and finish in seconds).

**B3. Stage 1, LoRA fine-tuning (2 nodes, 8 GPUs, 128 examples).** `8` is the GPU count, `128` the number of training examples, `99` a run label:
```
bash slurm/submit_lora.sh 8 128 99
```
It prints `Submitted batch job <ID>`. Follow the log (Ctrl+C stops following, not the job):
```
tail -f results/_slurm/lora_g8_n128_rep99_<ID>.log
```
Expected, in order:
```
ray_node: role=head ... gpus=4 ...
ray_node: role=worker ... gpus=4 ...
Requesting resources: {'CPU': 8, 'GPU': 1} * 8
Started training worker group of size 8:
  ... world_rank=0 ... node_rank=0   (ranks 0 to 3 on the first node)
  ... world_rank=4 ... node_rank=1   (ranks 4 to 7 on the second node)
Loading checkpoint shards: 100%  (about 4 minutes the first time on a node, under 30 seconds when the files are already cached)
trainable params: 41,943,040 || all params: 8,072,204,288 || trainable%: 0.5196
{'train_runtime': <about 20 to 25>, ... 'train_loss': <about 2.5 to 2.7>, 'epoch': 1.0}
```
After that, `srun: forcing job termination`, `Job step aborted` and a Slurm line `STEP <ID>.1 ... CANCELLED ... DUE to SIGNAL Killed` are the normal shutdown of the Ray nodes, not an error. Allow about 10 minutes plus queue time.

Pass: the `trainable params` line shows exactly those numbers, you see `train_loss` lines with `epoch: 1.0`, and there is no `Error` or `Traceback`. The runtime and loss vary slightly from run to run. Then check:
```
ls results/lora_g8_n128_rep99
squeue -u $USER
```
Expected: `adapter  lora__driver.jsonl  lora__rank0.jsonl ... lora__rank7.jsonl  ray`, and an empty `squeue` list.

Only one node available? Run `bash slurm/submit_lora.sh 4 64 98` instead. The expected output is the same, with a worker group of size 4 on one node. Then use `lora_g4_n64_rep98` in place of `lora_g8_n128_rep99` in B4.

**B4. Stage 2, merge the adapter into the base model (CPU, about 6 minutes).**
```
ADAPTER=results/lora_g8_n128_rep99/adapter OUT=results/merged/lora_g8_n128_rep99 sbatch slurm/merge.sbatch
```
It prints `Submitted batch job <ID>`. When it finishes, read `slurm-<ID>.out`. Expected last line:
```
merged results/lora_g8_n128_rep99/adapter -> results/merged/lora_g8_n128_rep99 in <about 300> s
```
Then check the output folder:
```
ls results/merged/lora_g8_n128_rep99
du -sh results/merged/lora_g8_n128_rep99
```
Expected: `config.json`, several `model-*.safetensors` files, `model.safetensors.index.json` and tokenizer files; the size is about 15 GB. If the job is killed for memory, the merge needs about 40 GB of RAM (the request is 96 GB).

**B5. Stage 3, generate responses with the merged model (1 node, 2 GPUs, 100 scenarios).** `1` is the number of replicas (each uses 2 GPUs), `100` the number of scenarios, `99` the run label, then the merged model folder:
```
bash slurm/submit_generate.sh 1 100 99 results/merged/lora_g8_n128_rep99
```
It prints `Submitted batch job <ID>`. Follow the log:
```
tail -f results/_slurm/gen_r1_n100_rep99_<ID>.log
```
Expected: after about 2 to 3 minutes of model start-up, and about 1.5 minutes of generating, the log ends with
```
replica 0: 100 scenarios done
```
Pass: that line appears, and:
```
wc -l results/gen_r1_n100_rep99/responses_replica0.ndjson
head -c 500 results/gen_r1_n100_rep99/responses_replica0.ndjson
```
show `100` lines and the start of a JSON record whose `"text"` field holds a coaching reply.

**B6. Freeze the responses for judging (a few seconds, no GPU).**
```
apptainer exec ~/sif/hpc.sif /opt/venvs/serve/bin/python -m src.judge.inputs --run_dir results/gen_r1_n100_rep99 --n 100 --out results/judge_input/responses_gen_r1_n100_rep99.ndjson
```
Expected: `froze 100 responses to results/judge_input/responses_gen_r1_n100_rep99.ndjson`. An error such as `indexes missing` or `empty responses` means generation did not finish correctly; go back to B5.

**B7. Stage 4, judge the responses with two models (1 judge unit, 4 GPUs, 100 responses).** One unit is one Qwen3-8B replica plus one Granite-4.1-8B replica, 2 GPUs each:
```
RESPONSES=results/judge_input/responses_gen_r1_n100_rep99.ndjson bash slurm/submit_judge.sh u1 100 99
```
It uses the `QWEN_DIR` and `GRANITE_DIR` you exported in B2, and prints `Submitted batch job <ID>`. Follow the log:
```
tail -f results/_slurm/judge_u1_n100_rep99_<ID>.log
```
Expected: about 5 to 8 minutes of model start-up and about 1.5 minutes of judging, then a JSON summary at the end of the log, like this (the numbers differ slightly between runs):
```
{
  "calls_per_judge": 500,
  "missing": {"qwen": 0, "granite": <0 to a few>},
  "missing_both": 0,
  "mean_abs_diff": {"completeness": ..., "correctness": ..., "faithfulness": ..., "hallucination": ..., "relevance": ...}
}
```
(The real output spreads this over several lines.) Pass: `calls_per_judge` is 500 (100 responses times 5 metrics) and `missing_both` is `0`. A few `missing` calls for one judge are possible and do not fail the check. The same summary is saved in `results/judge_u1_n100_rep99/join_summary.json`.

**B8. The whole pipeline in one job (1 node, 4 GPUs, 100 examples).** This runs LoRA, merge, generation and judging back to back inside one allocation, and is the check that the pipeline works end to end. `1` is the number of nodes, `100` the number of examples, `99` the run label:
```
bash slurm/submit_pipeline.sh 1 100 99
```
It uses `QWEN_DIR` and `GRANITE_DIR` from B2 and prints a job id. Follow the log:
```
tail -f results/_slurm/pipe_k1_n100_rep99_<ID>.log
```
Allow about 25 to 40 minutes after the job starts. When it ends, check the stage record:
```
cat results/pipe_k1_n100_rep99/stages.tsv
```
Expected, in this order, each line holding a stage name, `start` or `end`, and a Unix time:
```
job         start    ...
lora        start    ...
lora        end      ...
merge       start    ...
merge       end      ...
generation  start    ...
generation  end      ...
freeze      start    ...
freeze      end      ...
judging     start    ...
judging     end      ...
job         end      ...
```
Then the judging result:
```
cat results/pipe_k1_n100_rep99_judge/join_summary.json
```
Pass: `stages.tsv` has all twelve lines, no line contains `failed`, and `join_summary.json` shows `"calls_per_judge": 500` and `"missing_both": 0`. If a stage failed, the file ends with `<stage> failed`, and the log shows the error from that stage.

For comparison, the same pipeline with 1,000 examples took about 45 minutes on Wahab, and with 4,000 examples about 2 hours.

**B9. Optional: check the network between nodes.**
```
sbatch slurm/nccl_check.sbatch
```
The output goes to `~/nccl_<ID>.log`. Expected: a line like `NCCLCHECK world=2 per_op_s=<number> bus_bw_GBps=<about 3 to 4>`, and NCCL lines mentioning `NET/IB`, which shows it used InfiniBand. If the lines say `NET/Socket` instead, it fell back to ordinary TCP, so expect lower bandwidth.

**B10. Clean up.** The merged models are about 15 GB each:
```
rm -rf results/lora_g8_n128_rep99 results/merged results/gen_r1_n100_rep99 results/judge_input results/judge_u1_n100_rep99 results/pipe_k1_n100_rep99*
```

---

## If something goes wrong

| What you see | Cause and fix |
|---|---|
| `Permission denied` running a `.sh` file, or `FATAL: permission denied` from apptainer in a job log | Execute permission missing. Run the `chmod` line in A3, then resubmit. |
| `bad interpreter: ... ^M` or `$'\r': command not found` | Windows line endings. Run the `sed` line in A3. |
| `401 Client Error ... gated repo` in the training log | The Hugging Face access request is not approved yet, or `HF_TOKEN` is not set in the shell that submitted the job. See B1 and B2. |
| `Failed to connect to GCS ... within 5 seconds`, repeating | The Ray head did not start. Check the first lines of the log for an earlier error, `scancel` the job, fix it, and resubmit. |
| Job stays `PD` in `squeue` | Waiting for nodes. The Ray check and the smoke test each ask for whole nodes (4 GPUs). `squeue -u $USER -o "%i %T %r"` shows the reason. |
| `sbatch: error: invalid account` or `invalid partition` | Set your own account and partition (A3). |
| Merge job ends with `Killed` or an out-of-memory message | The merge needs about 40 GB of RAM. Use a CPU partition that gives the job its full 96 GB request (A3). |
| Generation or judging log: `No such file ... snapshots/` for a model | `QWEN_DIR` or `GRANITE_DIR` is not set in the shell that submitted the job. Repeat the exports in B2 and resubmit. |
| Generation or judging fails with a timeout waiting for the server | The GPUs were shared or the model files were slow to read. Resubmit once; the first start-up after a download is the slowest. |
| `results/... already exists; move it away first` | A run with the same label exists. Delete it (B10) or use a different run label (the last number). |
| `apptainer build` fails with "no space left" | Set `APPTAINER_TMPDIR` to a directory with at least 20 GB free (A2). |
| A4 ends with `FAILED:` instead of `OK` | The lines under `FAILED:` name the cause: a package version mismatch (the image is not the one described here), or `CUDA is not available` (the job did not get a GPU, or `--nv` was left out, or the driver on the node is too old; the image needs driver 525.60.13 or newer). |

Everything the container sets (environment variables, ports, temporary folders) is documented in `container/ENVIRONMENT.md`, and the design choices and known deviations are in `container/README.md`.
