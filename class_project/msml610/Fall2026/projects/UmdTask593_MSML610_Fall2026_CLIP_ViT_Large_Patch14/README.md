# CLIP Tutorial

- Learn CLIP (`openai/clip-vit-large-patch14`) in 60 minutes, applied to
  multimodal sentiment analysis of tweets with an image (MVSA-Multiple)
- Task: predict negative / neutral / positive from the image and text of a
  post, with CLIP frozen and small heads trained on top

## Quick Start
- Get the data, in one of two ways:
  - **Fast**: download the
    [processed data](https://drive.google.com/file/d/1ZBOluNpr7iYw-B12t1i_RDuqMrWPEdWA/view?usp=sharing)
    (4 GB: labels, CLIP embeddings, H3 token features) and unzip it into
    `data/`, so that `data/processed/` contains `labels.csv`,
    `clip_embeddings.npz`, and `clip_tokens/`
  - **From scratch**: download MVSA-Multiple from
    [Kaggle](https://www.kaggle.com/datasets/vincemarcs/mvsamultiple) into
    `data/raw/MVSA/` (`data/` and `labelResultAll.txt`); the notebook then
    builds the labels and embeddings (~3 h on CPU), and the H3 token features
    come from `python extract_tokens.py text`, then `image` (~3 h)
- `clip.API.ipynb` and the misclassified-post grid also need the raw images
- Build the image and launch Jupyter:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask593_MSML610_Fall2026_CLIP_ViT_Large_Patch14
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- For more information on the Docker scripts see
  [docker_scripts.README.md](docker_scripts.README.md)

## Tutorial Notebooks
1. [`clip.API.ipynb`](clip.API.ipynb): what CLIP is, preprocessing,
   embeddings, cosine similarity, zero-shot classification, and when to use it
2. [`clip.example.ipynb`](clip.example.ipynb): sentiment of tweets with
   baselines, 3 fusion heads, analysis, and robustness checks (seeds and
   leakage)

- [`clip_utils.py`](clip_utils.py): all the logic used by the notebooks
- [`extract_tokens.py`](extract_tokens.py): extracts the token features for H3
- [`test/test_clip_utils.py`](test/test_clip_utils.py): unit tests
  (`pytest test/test_clip_utils.py` inside the container)

## Models
- **Baselines**: majority class, zero-shot CLIP (image and text prompts), and
  linear probes on the image, text, or concatenated embeddings
- **H1 Stack**: standardize each 768-d embedding, average them with weights
  1/2, then a linear classifier (2.3K parameters)
- **H2 Gated fusion**: the text embedding is the anchor; the image is added
  through a bounded gate `g = 0.05 + 0.9 * sigmoid(.)` computed from both
  embeddings and their cosine, then an FFN and a small classifier (0.69M)
- **H3 Token cross-attention**: image tokens (CLS + 8x8 pooled patches) and
  text tokens attend to each other in both directions, then mean + attention
  pooling and a linear classifier (1.5M)
- All trained models use the same loop: class-weighted cross-entropy, AdamW
  (lr 1e-3, weight decay 1e-2), batch 128, 20 epochs, and the weights of the
  best validation epoch

## Results (test split, 1,703 posts)

| Model | Macro F1 | Accuracy | Macro F1 over seeds |
|---|---|---|---|
| H3 Cross-attention | 0.560 | 0.695 | 0.566 ± 0.027 (3 seeds) |
| H2 Gated | 0.541 | 0.639 | 0.539 ± 0.007 |
| H1 Stack | 0.517 | 0.596 | 0.520 ± 0.002 |
| LogReg (concat) | 0.504 | 0.581 | 0.502 ± 0.007 |
| LogReg (text) | 0.502 | 0.581 | 0.503 ± 0.003 |
| LogReg (image) | 0.491 | 0.570 | 0.493 ± 0.005 |
| Zero-shot (image+text) | 0.401 | 0.579 | - |
| Majority class | 0.266 | 0.665 | - |

- Macro F1 is the main metric, since 66% of the posts are positive
- Seeds: 5 seeds per model (3 for H3), mean ± std
- Leakage: 17% of the test posts overlap with training (mostly reposted
  images); on the clean posts every model keeps its score within 1.5
  points
- See the Summary of `clip.example.ipynb` for the findings and limitations

## Team
- **Eunsoo Suk** (project lead, models)
  - Project setup, MVSA label aggregation, and the stratified split
  - CLIP embedding extraction with caching, and the token features for H3
    (`extract_tokens.py`)
  - `clip.API.ipynb` tutorial
  - Baselines (majority class, zero-shot, linear probes) and the shared
    training loop with the same epochs for every model
  - Design and implementation of the fusion heads H1, H2, and H3
  - Robustness checks (multiple seeds, leakage between splits), the final
    Summary, and this README
- **Fnu Hardik**
  - First README and notebook Summary, and the "When to Use CLIP" section
  - Docker test fix
  - Video editing and upload
- **Nishanth Reddy Adidela**
  - Docker setup synced with the course template
  - Unit tests (`test/test_clip_utils.py`)
  - Analysis section (modality ablation, label disagreement, similarity bins,
    misclassified posts, image types)

## Use of Claude Code Skills
- We did not run the repo's `.claude/skills`; all three of us (Eunsoo Suk,
  Fnu Hardik, Nishanth Reddy Adidela) used Claude directly for code review,
  debugging, and the robustness checks (multiple seeds, leakage between
  splits)

## Changelog
- 2026-12-02: Analysis, robustness checks (seeds, leakage), full README
- 2026-11-26: Initial release
