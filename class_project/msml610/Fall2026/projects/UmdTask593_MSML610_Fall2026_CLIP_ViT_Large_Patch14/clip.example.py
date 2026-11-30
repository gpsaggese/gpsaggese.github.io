# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multimodal Sentiment Analysis with CLIP
#
# This notebook predicts the sentiment (negative / neutral / positive) of
# tweets that contain both an image and a text, using frozen
# **CLIP ViT-L/14** embeddings.
#
# Plan:
# 1. Load the MVSA-Multiple posts and their cached CLIP embeddings.
# 2. Build baselines: majority class, zero-shot CLIP, logistic regression.
# 3. Train a custom fusion head on top of the frozen embeddings.
# 4. Compare all models on the same test set.
#
# The data preparation and embedding extraction are in `clip_utils.py`; see
# `clip.API.ipynb` for an introduction to the CLIP API.
#
# References:
# - Niu et al., *Sentiment Analysis on Multi-view Social Data*, MMM 2016
#   (MVSA dataset)
# - Xu and Mao, *MultiSentiNet*, CIKM 2017 (label aggregation)
# - Radford et al., *Learning Transferable Visual Models From Natural Language
#   Supervision*, 2021 (CLIP)

# %% [markdown]
# ## Imports

# %%
# %load_ext autoreload
# %autoreload 2

# System libraries.
import logging
import os

# Third-party libraries.
import pandas as pd
import torch

# Use all CPU cores for the CLIP text encoder.
torch.set_num_threads(os.cpu_count())

# %%
import helpers.hdbg as hdbg
import helpers.hnotebook as hnotebook

import clip_utils as cliputil

_LOG = logging.getLogger(__name__)

# Initialize notebook configuration and logging.
hdbg.init_logger(verbosity=logging.INFO)
hnotebook.config_notebook()
cliputil.init_loggers(_LOG)

# %% [markdown]
# ## Load the Data
#
# The first run of the cells below builds the post table and extracts the
# CLIP embeddings (about 3 hours on CPU). Later runs load both from
# `data/processed/` in a few seconds.

# %%
LABELS_PATH = "data/processed/labels.csv"
CACHE_PATH = "data/processed/clip_embeddings.npz"

# Build the post table and the embedding cache only if they are missing.
if not os.path.exists(LABELS_PATH):
    cliputil.build_mvsa_table("data/raw/MVSA", LABELS_PATH)
if not os.path.exists(CACHE_PATH):
    cliputil.extract_embeddings(pd.read_csv(LABELS_PATH), CACHE_PATH)
df, emb = cliputil.load_project_data(LABELS_PATH, CACHE_PATH)
print(f"Posts: {len(df)}  Image embeddings: {emb['image'].shape}  "
      f"Text embeddings: {emb['text'].shape}")

# %% [markdown]
# The classes are imbalanced, and the stratified split keeps the same
# proportions in train, validation, and test.

# %%
cliputil.summarize_splits(df)

# %% [markdown]
# ## Evaluation Protocol
#
# - **Main metric: macro F1**, the average F1 over the 3 classes. With about
#   2/3 positive posts, a model that always says "positive" already gets high
#   accuracy, while its macro F1 stays low.
# - Hyperparameters are chosen on the **validation** split. The **test**
#   split is used only to report the final numbers.
# - **Same training budget for every trained model**: the linear baselines
#   and the 3 fusion heads all use the same loop (class-weighted
#   cross-entropy, AdamW, batch 128, learning rate 1e-3, weight decay 1e-2)
#   for exactly `EPOCHS` epochs. The weights of the epoch with the best
#   validation macro F1 are kept.

# %%
EPOCHS = 20
TRAIN = dict(epochs=EPOCHS, batch_size=128, lr=1e-3, weight_decay=1e-2)

y = df["label_id"].to_numpy()
train_idx = cliputil.split_indices(df, "train")
val_idx = cliputil.split_indices(df, "val")
test_idx = cliputil.split_indices(df, "test")

results = {}
test_preds = {}
histories = {}


def add_result(name, model, make_batch):
    """
    Evaluate a trained model on the test split and store the results.
    """
    probs, gates = cliputil.predict_head(model, make_batch, test_idx)
    y_pred = probs.argmax(axis=1)
    results[name] = cliputil.evaluate(y[test_idx], y_pred)
    test_preds[name] = (y[test_idx], y_pred)
    return gates

# %% [markdown]
# ## Baseline 0: Majority Class
#
# Always predict the most frequent training label. Every model must beat
# this.

# %%
_, y_train = cliputil.split_xy(df, emb["image"], "train")
_, y_test = cliputil.split_xy(df, emb["image"], "test")

y_pred = cliputil.majority_baseline(y_train, len(y_test))
results["Majority class"] = cliputil.evaluate(y_test, y_pred)
test_preds["Majority class"] = (y_test, y_pred)
cliputil.results_table(results)

# %% [markdown]
# ## Baseline 1: Zero-Shot CLIP
#
# No training: compare each image and each text with one prompt per class,
# as in `clip.API.ipynb`, and average the two probability vectors. Only the
# prompts need the CLIP text encoder.

# %%
model, processor = cliputil.load_clip()

image_prompts = [
    "a photo with a negative mood",
    "a photo with a neutral mood",
    "a photo with a positive mood",
]
text_prompts = [
    "a negative message",
    "a neutral message",
    "a positive message",
]

probs_img = cliputil.zero_shot_probs(
    emb["image"][test_idx], image_prompts, model, processor
)
probs_txt = cliputil.zero_shot_probs(
    emb["text"][test_idx], text_prompts, model, processor
)
y_pred = ((probs_img + probs_txt) / 2).argmax(axis=1)
name = "Zero-shot (image+text)"
results[name] = cliputil.evaluate(y[test_idx], y_pred)
test_preds[name] = (y[test_idx], y_pred)
cliputil.results_table(results)

# %% [markdown]
# ## Baseline 2: Logistic Regression on Frozen Embeddings
#
# A linear classifier (logistic regression) on 3 inputs:
# - `image`: image embedding only
# - `text`: text embedding only
# - `concat`: both embeddings side by side
#
# The features are standardized with the training mean and std. It is
# trained with the same loop and number of epochs as the fusion heads.

# %%
for kind in cliputil.FEATURE_SETS:
    X = cliputil.build_features(emb, kind)
    name = f"LogReg ({kind})"
    clf = cliputil.make_linear_head(X, train_idx)
    clf, histories[name] = cliputil.train_head(
        clf, cliputil.feature_batch(X), y, train_idx, val_idx, **TRAIN
    )
    add_result(name, clf, cliputil.feature_batch(X))

# %% [markdown]
# ## Baseline Results

# %%
cliputil.results_table(results)

# %% [markdown]
# Each row of a confusion matrix sums to 1, so the diagonal is the recall of
# each class.

# %%
cliputil.plot_confusion_matrices(test_preds)

# %% [markdown]
# ## Custom Fusion Heads
#
# We train 3 small heads on top of the frozen CLIP features, with the same
# training settings (`TRAIN`) as the linear baselines.
#
# | Head | Input | Idea |
# |---|---|---|
# | H1 Stack | 768-d embeddings | standardize, average image and text, linear layer |
# | H2 Gated fusion | 768-d embeddings | text is the anchor; the image is added through a learned gate |
# | H3 Cross-attention | token features | image and text tokens attend to each other |

# %% [markdown]
# ### H1: Stack Head
#
# Each modality is standardized with the training mean and std, the two are
# averaged with fixed weights 1/2, and one linear layer predicts the class.
# This tests whether summing in CLIP's shared space works as well as
# concatenation.

# %%
emb_batch = cliputil.embedding_batch(emb)

h1 = cliputil.make_stack_head(emb, train_idx)
print("H1 parameters:", cliputil.count_params(h1))
h1, histories["H1 Stack"] = cliputil.train_head(
    h1, emb_batch, y, train_idx, val_idx, **TRAIN
)
add_result("H1 Stack", h1, emb_batch)
cliputil.results_table(results)

# %% [markdown]
# ### H2: Gated Fusion (anchor = text)
#
# The text is the main input. The image is added as `z + g * a`, where the
# gate `g` (one number per post, between 0.05 and 0.95) is computed from both
# modalities and their CLIP cosine similarity. The gate starts at 0.5.

# %%
h2 = cliputil.GatedFusionHead(anchor="text")
print("H2 parameters:", cliputil.count_params(h2))
h2, histories["H2 Gated"] = cliputil.train_head(
    h2, emb_batch, y, train_idx, val_idx, **TRAIN
)
h2_gates = add_result("H2 Gated", h2, emb_batch)
cliputil.results_table(results)

# %% [markdown]
# The gate shows how much each post relies on the image. A higher mean `g`
# for a class means the head uses the image more for that class.

# %%
cliputil.gate_table(h2_gates, y[test_idx])

# %% [markdown]
# ### H3: Token-Level Cross-Modal Attention
#
# H3 needs the token features (CLS + 8x8 image patches, and all text tokens),
# extracted once with `python extract_tokens.py text` and
# `python extract_tokens.py image`. They are read from disk batch by batch.

# %%
TOKENS_DIR = "data/processed/clip_tokens"
tok = cliputil.load_token_features(TOKENS_DIR)
assert (tok["ids"] == df["id"].to_numpy()).all(), "Token features do not match df"
tok_batch = cliputil.token_batch(tok)

h3 = cliputil.TokenCrossAttentionHead()
print("H3 parameters:", cliputil.count_params(h3))
h3, histories["H3 Cross-attn"] = cliputil.train_head(
    h3, tok_batch, y, train_idx, val_idx, **TRAIN
)
add_result("H3 Cross-attn", h3, tok_batch)
cliputil.results_table(results)

# %% [markdown]
# ## Results

# %%
cliputil.plot_history(histories)

# %%
cliputil.results_table(results)

# %%
cliputil.plot_confusion_matrices(test_preds)

# %% [markdown]
# ## Analysis
#
# - The tables above score each model on the whole test set
# - The cells below look at where the models differ, on the same test posts:
#   - Does the image help beyond the text alone?
#   - Which modality does a model follow when the text and image labels differ?
#   - Does the image-text similarity change the accuracy and the H2 gate?
#   - Which posts does H3 get wrong?
#   - Does the type of image matter?

# %%
# Select the test posts and their embeddings, in the same row order as
# `test_preds` and `h2_gates` (`test_idx` is sorted, as in `predict_head()`).
df_test = df.iloc[test_idx]
test_image_emb = emb["image"][test_idx]
test_text_emb = emb["text"][test_idx]
print("df_test.shape=", df_test.shape)
print("test_image_emb.shape=", test_image_emb.shape)

# %% [markdown]
# ### Modality ablation
#
# - Compare image-only, text-only, and image+text models by macro F1
# - `gain_vs_text` is the gain over the text-only probe, in macro F1 points

# %%
# Compare the models by input modality.
cliputil.modality_ablation_table(results)

# %% [markdown]
# **Interpretation**
# - The image alone (0.490) is almost as informative as the text alone (0.502),
#   but plain concatenation adds only 0.2 points
# - The gain comes from how the modalities are fused: H2 adds 4.0 points and H3
#   adds 5.8 points over the text-only probe

# %% [markdown]
# ### Label disagreement between text and image
#
# - In some posts the text label and the image label differ
# - The label rule keeps such a post only if one side is neutral, and gives it
#   the label of the other side
# - If `neutral_side` is `text`, the label is the image label, so
#   `follows_image` is the accuracy
# - If `neutral_side` is `image`, the label is the text label, so
#   `follows_text` is the accuracy

# %%
# Check which side each model follows when the text and image labels differ.
cliputil.label_disagreement_table(df_test, test_preds)

# %% [markdown]
# **Interpretation**
# - H3 follows the labeled side most often (0.692 when only the image carries
#   the label, 0.730 when only the text does) and makes the fewest
#   opposite-polarity predictions (0.084 and 0.099)
# - H2 follows the image more than the text (0.665 vs 0.536)
# - The majority class scores 0.795 and 0.869 here, since most of these posts
#   are positive, so read these accuracies against that base rate

# %% [markdown]
# ### Image-text similarity
#
# - The CLIP cosine similarity between the image and the text of a post
#   measures how well the two match
# - Split the test posts into 4 bins with about the same number of posts, from
#   the least to the most similar

# %%
# Compute the image-text similarity of each test post and split it into bins.
sim = cliputil.image_text_similarity(test_image_emb, test_text_emb)
sim_bins = cliputil.similarity_bins(sim, n_bins=4)
print("bins=", sorted(set(sim_bins)))

# %% [markdown]
# Macro F1 of each model in each bin.

# %%
# Score every model on the posts of each similarity bin.
cliputil.metrics_by_group(sim_bins, test_preds)

# %% [markdown]
# Mean H2 gate in each bin: a higher gate means H2 relies more on the image.

# %%
# Average the H2 gate in each similarity bin.
cliputil.gate_by_group(sim_bins, h2_gates)

# %% [markdown]
# **Interpretation**
# - The fusion heads do better when the image and text agree: H3 goes from
#   0.489 in Q1 to 0.619 in Q4, and H2 from 0.498 to 0.583
# - The H2 gate moves the same way but only weakly, from 0.766 to 0.823
# - The test set has only 130 negative posts, so compare Q1 with Q4 and not
#   neighboring bins

# %% [markdown]
# ### Misclassified posts
#
# - The confusion matrices in the Results section show which classes each model
#   confuses
# - Here we look at 9 random test posts that H3 gets wrong
# - The title of each post shows its true and predicted label

# %%
# Show 9 random test posts that H3 misclassifies.
y_true_h3, y_pred_h3 = test_preds["H3 Cross-attn"]
cliputil.plot_misclassified_grid(df_test, y_true_h3, y_pred_h3, n=9)

# %% [markdown]
# **Interpretation**
# - 7 of the 9 posts are neutral posts predicted positive, and 2 are positive
#   posts predicted neutral
# - Several are plain announcements with a pleasant image, such as three job ads
#   (ids 3822, 3860, 6032)
# - This sample has no negative post, and 9 posts are too few to say more

# %% [markdown]
# ### Image types (bonus)
#
# - Tag each test image as a meme, a photo, or a screenshot with zero-shot CLIP
# - Compare each model by image type, with accuracy and with macro F1

# %%
# Tag the type of each test image with zero-shot CLIP.
image_types = cliputil.tag_image_types(test_image_emb, model, processor)
print("image types=", sorted(set(image_types)))

# %% [markdown]
# Accuracy of each model for each image type.

# %%
# Score every model on the posts of each image type, by accuracy.
cliputil.metrics_by_group(image_types, test_preds, metric="accuracy")

# %% [markdown]
# Macro F1 of each model for each image type, our main metric.

# %%
# Score every model on the posts of each image type, by macro F1.
cliputil.metrics_by_group(image_types, test_preds, metric="macro_f1")

# %% [markdown]
# **Interpretation**
# - On macro F1, every trained model scores highest on photos, and H3 stays
#   above 0.51 on all three types
# - On memes, `concat` and H1 (0.419, 0.418) fall below the text-only probe
#   (0.452), while H2 and H3 reach 0.516 and 0.520
# - On memes, H3 accuracy (0.613) is below the majority baseline (0.619), and
#   memes are only 155 posts

# %% [markdown]
# ## Summary
#
# - **Accuracy is misleading here**: the majority class reaches 0.665
#   accuracy but only 0.266 macro F1, because it never predicts negative or
#   neutral.
# - **Zero-shot CLIP** (macro F1 0.401) beats the majority class without any
#   training, but it is the weakest CLIP model: CLIP learned from captions
#   that describe what is in an image, not how it feels.
# - **Logistic regression on frozen embeddings** gains about 0.1 macro F1
#   over zero-shot. Text (0.502) is slightly more useful than image (0.489),
#   and `concat` (0.504) adds little over text alone.
# - **Fusion heads** improve further:
#   - H1 Stack (0.517): averaging the two embeddings in CLIP's shared space
#     works at least as well as concatenating them, with only 2,307
#     parameters.
#   - H2 Gated (0.541): the mean gate is about 0.8 for every class, so the
#     head relies heavily on the image on top of the text, slightly less for
#     positive posts.
#   - H3 Cross-attention (0.560, accuracy 0.695): the best model, since
#     image and text tokens can attend to each other.
# - **H3 overfits quickly**: its best validation macro F1 is at epoch 1,
#   and later epochs lower the validation score while the training loss
#   keeps falling. Early stopping on validation keeps the epoch 1 weights,
#   but stronger regularization or fewer parameters (1.5M) may help.
# - **Negative posts remain the hardest class** (130 test posts out of
#   1,703): even H3 recalls only 44% of them.
#
# Next steps: tune the zero-shot prompts, regularize H3 (dropout, smaller
# hidden size), and inspect the misclassified posts for sarcasm and text
# inside images.
