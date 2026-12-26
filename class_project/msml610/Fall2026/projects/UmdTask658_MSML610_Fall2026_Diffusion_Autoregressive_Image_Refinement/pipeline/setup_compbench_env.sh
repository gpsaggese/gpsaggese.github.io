#!/bin/bash
# One-time setup of the T2I-CompBench evaluator env (BLIP-VQA + UniDet). Run inside an srun on a
# GPU node:   bash setup_compbench_env.sh 2>&1 | tee setup_compbench.log
# Do NOT paste these lines into the interactive shell (set -e would end the srun on any error).
# detectron2 is compiled from source, so a CUDA toolkit close to 11.7 must be on PATH (nvcc).
set -euo pipefail
R=/fs/nexus-scratch/vyomwal5/dfar_results
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1            # pip's cache would roughly double the env's disk use
export TORCH_HOME=/fs/nexus-scratch/vyomwal5/.cache/torch   # BLIP-VQA checkpoint (~1.4 GB) goes here, not in home
source /fs/nexus-scratch/vyomwal5/anaconda3/etc/profile.d/conda.sh

mkdir -p $R/external && cd $R/external
[ -d T2I-CompBench ] || git clone https://github.com/Karine-Huang/T2I-CompBench.git
cd T2I-CompBench
git rev-parse HEAD > $R/external/t2icompbench_commit.txt   # record the evaluator version for the paper

module load cuda/11.7 2>/dev/null || module load cuda 2>/dev/null || true
which nvcc && nvcc --version | tail -1

conda env list | grep -q "^t2icb " || conda create -y -n t2icb python=3.9
conda activate t2icb
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
# requirements.txt pins torch 2.0.1 and builds detectron2 at a fixed commit. detectron2's setup.py
# imports torch, so it must be built WITHOUT pip's build isolation (an isolated build has no torch).
grep -v "detectron2" requirements.txt > /tmp/t2icb_requirements_$$.txt
pip install -r /tmp/t2icb_requirements_$$.txt
D2=$(grep "detectron2" requirements.txt | head -1)
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}
export FORCE_CUDA=1
python -c "import detectron2" 2>/dev/null || pip install --no-build-isolation "$D2"
python -m spacy download en_core_web_sm
pip install word2number gdown

mkdir -p UniDet_eval/experts/expert_weights && cd UniDet_eval/experts/expert_weights
[ -f Unified_learned_OCIM_RS200_6x+2x.pth ] || wget -q "https://huggingface.co/shikunl/prismer/resolve/main/expert_weights/Unified_learned_OCIM_RS200_6x%2B2x.pth" -O "Unified_learned_OCIM_RS200_6x+2x.pth"
# dpt_hybrid-midas (depth) is only for 3D-spatial, which we do not run; skipped to save space.
gdown "https://docs.google.com/uc?id=1C4sgkirmgMumKXXiLOPmCKNTZAc3oVbq"   # R50 weights used by numeracy_eval.py
ls -la
for W in "Unified_learned_OCIM_RS200_6x+2x.pth" "Unified_learned_OCIM_R50_6x+2x.pth"; do
  [ -s "$W" ] || { echo "Missing $W (spatial needs RS200, numeracy needs R50)"; exit 1; }
done
python -c "import detectron2, torch; print('detectron2 ok', torch.__version__, torch.cuda.is_available())"
conda clean -y --tarballs >/dev/null
du -sh $(conda info --base)/envs/t2icb $R/external/T2I-CompBench
echo "Evaluator env ready."