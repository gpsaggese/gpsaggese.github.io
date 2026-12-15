# Docker Images and the CPU Smoke Run

The project has two Docker images built from the same pinned `requirements.txt`:

| Image | Dockerfile | Built with | Used for | Size |
|---|---|---|---|---|
| `gpsaggese/umd_project_umdtask778_..._logic` | `Dockerfile` | `docker_build.sh` | Notebooks, unit tests, CPU smoke run (class requirement) | ~3.5 GB on disk (0.8 GB compressed) |
| `gpsaggese/umd_project_umdtask778_..._logic_gpu` | `Dockerfile.gpu` | `docker_build_gpu.sh` | Training and evaluation on NVIDIA GPUs | several GB (CUDA wheels) |

The only difference is PyTorch. The CPU image installs the CPU build of
`torch==2.15.0` from the PyTorch CPU index and skips the CUDA-only pins
(`triton`, `nvidia-*`, `cuda-*`). The GPU image installs `requirements.txt`
exactly, CUDA 13 wheels included. Every other package has the same version in
both images, so a result reproduced on a laptop and one trained on a GPU come
from the same code and libraries.

## CPU Image (Class Image)

- Build it and run the notebooks, as in every class project:
  ```bash
  > ./docker_build.sh
  > ./docker_jupyter.sh          # Jupyter Lab on http://localhost:8888
  ```
- Run the CPU smoke run (below) inside the image:
  ```bash
  > ./docker_cmd.sh 'cd /git_root/class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic && python smoke_cpu.py --out /tmp/smoke'
  ```
- Run the class Docker tests (build, both notebooks, smoke run and fast unit
  tests inside the container). They use the repo-wide test helpers, so run
  them from the repo root with the root `pytest.ini`; `-o addopts=` lifts the
  `--ignore-glob=test_docker_*.py` that keeps them out of normal runs:
  ```bash
  > cd $(git rev-parse --show-toplevel)
  > PYTHONPATH=.:helpers_root python -m pytest -c pytest.ini --rootdir=. -o addopts= \
      class_project/msml610/Fall2026/projects/UmdTask778_MSML610_Fall2026_Create_a_Small_Language_Model_for_Logic/test/test_docker_template.py
  ```
  - `test3` alone (smoke run + fast unit tests in the container) takes ~20 s
    once the image is built.

## GPU Image

- Requirements on the host: an NVIDIA driver for CUDA 13 and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
  (it provides `docker run --gpus`).
- Build it (linux/amd64 only, because the CUDA wheels are x86-64 only):
  ```bash
  > ./docker_build_gpu.sh
  ```
- vLLM is optional. RFT sampling, GRPO with `--use-vllm` and `seed_eval.py`
  are much faster with it, and the scripts fall back to Hugging Face generation
  without it. Each vLLM release pins its own torch, so pick the release built
  for torch 2.15 and pass it explicitly:
  ```bash
  > ./docker_build_gpu.sh --build-arg VLLM_VERSION=<version>
  ```
- Check the GPUs and run a stage (all GPUs attached, repo mounted at
  `/git_root`):
  ```bash
  > ./docker_cmd_gpu.sh 'python -c "import torch; print(torch.cuda.device_count())"'
  > ./docker_cmd_gpu.sh 'cd /git_root/<project dir> && torchrun --nproc_per_node 4 pretrain.py --size q125m ...'
  ```
  - The full commands of every stage are in the project `README.md`.

### On Zaratan (Apptainer, No Docker)

HPC clusters do not run Docker; they run Apptainer (Singularity), which can
convert a Docker image. Build the GPU image on a machine with Docker, then:

```bash
# On the machine with Docker.
> docker save gpsaggese/umd_project_umdtask778_msml610_fall2026_create_a_small_language_model_for_logic_gpu \
    -o slm_gpu.tar
> rsync -av slm_gpu.tar <user>@login.zaratan.umd.edu:/scratch/zt1/project/msml610/user/<user>/
# On Zaratan.
> apptainer build slm_gpu.sif docker-archive://slm_gpu.tar
> apptainer exec --nv --bind $PWD slm_gpu.sif python -c "import torch; print(torch.cuda.is_available())"
```

`--nv` exposes the node's GPUs. The team's cluster runs did not use this
image: they used a Python environment on Zaratan with the same libraries (and a
separate environment with its own torch version for vLLM sampling). The GPU
image is for reproducing the runs elsewhere.

## CPU Smoke Run

`smoke_cpu.py` runs the real training scripts, in pipeline order, with the
tiny settings of `configs/smoke_cpu.json`:

| Stage | Script | Smoke setting |
|---|---|---|
| corpus | `build_corpus.py` | M1 arithmetic + L1 logic generators, 400-token BPE tokenizer |
| pretrain | `pretrain.py` | `qtiny` (2-layer Qwen2-style), 16k tokens |
| sft | `sft.py` | 128 synthetic examples, 1 epoch, pass@k validation |
| sample | `posttrain_sample.py` | 16 problems × 2 samples, Hugging Face backend |
| rft | `sft.py --extra-pairs` | fine-tune on the correct samples |
| grpo | `grpo.py --cpu` | 2 GRPO steps with the exact-match reward |
| evaluate | `evaluate.py` | greedy + pass@2 on the two synthetic test sets |

- It checks that every stage runs end to end: shapes, file formats,
  checkpoints, metrics files and the run ledger. The model is far too small to
  learn the tasks, so accuracy is not checked (it is 0).
- It reads no real data and downloads nothing: real-data options point to an
  empty directory, so it behaves the same on a laptop and on the cluster.
- Takes seconds on a laptop (3 s on an M-series Mac, ~21 s inside the CPU Docker
  image, mostly the first import of torch) and a few minutes on a slow CPU
  node (174 s on a Zaratan CPU node).
- Outputs go to `--out` (default `models/smoke_cpu/`, gitignored), with a
  summary in `<out>/smoke_summary.json`.

```bash
> python smoke_cpu.py --out models/smoke_cpu
> python smoke_cpu.py --out models/smoke_cpu --stages corpus pretrain sft   # a subset
```

The settings are command-line flags of each script, so a new stage option is
added to the config as `"--flag": value` with no code change. `true` becomes a
bare flag and a list becomes several values (e.g., `"--ks": [1, 2]`).

## Why the Dockerfile Differs From the Template

The class policy is to keep `Dockerfile` and `requirements.txt` identical to the
template unless the dependencies are hard to maintain. This project needs
mutually compatible versions of torch, transformers, tokenizers, datasets,
accelerate and TRL, so `requirements.txt` is generated with `pip-compile` from
`requirements.in`. Two further changes:

- **CPU torch in the class image.** The pinned CUDA wheels add ~4 GB that a
  notebook on a laptop never uses.
- **`ipykernel` pinned below 7.** `ipykernel` 7.x randomly stops answering
  execute requests, which hangs `jupyter nbconvert --execute` (the notebook
  tests). The template's Dockerfile already asked for `ipykernel<7`, but
  `requirements.txt` pinned 7.4.0, so pip could not satisfy both and the image
  did not build. `requirements.in` now says `ipykernel<7` and
  `requirements.txt` pins 6.31.0.
