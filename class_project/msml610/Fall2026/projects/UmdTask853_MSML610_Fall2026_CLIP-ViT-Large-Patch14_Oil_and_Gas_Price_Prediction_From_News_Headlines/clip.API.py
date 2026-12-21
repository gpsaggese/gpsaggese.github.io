# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---
# %% [markdown]
# # CLIP ViT-L/14: API tutorial
# GeoEnergy | MSML610 | University of Maryland
#
# This notebook introduces the frozen CLIP interface used for energy news forecasting. Run from the project root using the supplied Docker environment. First execution requires internet access and several GB of model-cache space. CPU inference is supported. Examples are illustrative, not historical observations or forecasting results.
#
# ## 1. Architecture
# CLIP jointly trains an image encoder and a text encoder using contrastive image–caption matching. ViT-L/14 uses 14-pixel image patches; its projected text and image representations share a 768-dimensional space. The text encoder accepts at most 77 tokens including special tokens. We freeze both towers; only the downstream forecasting model is trained.
#
# For normalized representations $u$ and $v$, cosine similarity is $u^T v$. CLIP was not trained specifically for commodity returns.
#
# References: [CLIP paper](https://arxiv.org/abs/2103.00020), [checkpoint](https://huggingface.co/openai/clip-vit-large-patch14), [API documentation](https://huggingface.co/docs/transformers/v4.53.2/model_doc/clip).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display
from PIL import Image, ImageDraw
from clip_utils import load_clip, encode_texts, cosine_similarity
from clip_features import MODEL_ID, make_daily_clip_table
from forecast_utils import EVENT_PROMPTS

model, processor, device = load_clip()
assert not model.training
assert not any(p.requires_grad for p in model.parameters())
print(MODEL_ID, device, model.config.projection_dim)

# %% [markdown]
# ## 2. Tokenization
# Padding makes a batch rectangular; attention masks distinguish padding from valid tokens. Truncation can discard information in long articles.

# %%
headlines = [
    "OPEC announces a reduction in oil production.",
    "Oil demand weakens as economic activity slows.",
    "Cold weather increases demand for natural gas.",
    "OPEC announces an increase in oil production.",
]
tokens = processor(text=headlines, padding=True, truncation=True,
                   max_length=77, return_tensors="pt")
print({k: tuple(v.shape) for k, v in tokens.items()})
print(processor.tokenizer.convert_ids_to_tokens(tokens.input_ids[0].tolist()))

# %% [markdown]
# ## 3. Frozen text representations
# The public encoder batches inputs, disables gradient tracking and normalizes each projected vector.

# %%
vectors = encode_texts(headlines, model=model, processor=processor, device=device)
assert vectors.shape == (len(headlines), 768)
assert np.isfinite(vectors).all()
np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
print(vectors.shape, vectors.dtype)

# %% [markdown]
# ## 4. Semantic similarity and direction sensitivity
# Similar topics can have opposite economic implications. Compare production increases and decreases rather than assuming that similarity encodes direction.

# %%
similarity = cosine_similarity(vectors, vectors)
display(pd.DataFrame(similarity, index=headlines, columns=headlines).round(3))
fig, ax = plt.subplots(figsize=(6, 4))
im = ax.imshow(similarity, vmin=-1, vmax=1, cmap="coolwarm")
ax.set(xticks=range(4), yticks=range(4), title="Headline cosine similarity")
fig.colorbar(im, ax=ax)
plt.show()

# %% [markdown]
# ## 5. Energy-event prompt features
# These similarities are not calibrated probabilities, causal effects or price forecasts. Prompt wording affects the representation.

# %%
prompt_vectors = encode_texts(EVENT_PROMPTS, model=model, processor=processor, device=device)
scores = cosine_similarity(vectors, prompt_vectors)
display(pd.DataFrame(scores, index=headlines, columns=EVENT_PROMPTS).round(3))
variants = ["oil production falls", "oil production rises", "a reduction in crude supply"]
variant_vectors = encode_texts(variants, model=model, processor=processor, device=device)
display(pd.DataFrame(cosine_similarity(vectors, variant_vectors), index=headlines, columns=variants).round(3))

# %% [markdown]
# ## 6. Image tower and zero-shot comparison
# A synthetic shape image demonstrates the shared embedding interface without requiring an external image dataset. Softmax scores are relative to the supplied candidate labels; this is not an image-classification benchmark.

# %%
image = Image.new("RGB", (224, 224), "white")
ImageDraw.Draw(image).ellipse((42, 42, 182, 182), fill="red")
labels = ["a red circle", "a blue square", "a green triangle"]
inputs = processor(text=labels, images=image, padding=True, return_tensors="pt")
with torch.inference_mode():
    output = model(**{k: v.to(device) for k, v in inputs.items()})
    probabilities = output.logits_per_image.softmax(dim=-1).cpu().numpy()[0]
display(image)
display(pd.Series(probabilities, index=labels, name="Candidate-relative score"))

# %% [markdown]
# ## 7. Daily aggregation
# The following dates are illustrative eligible forecast dates, not publication dates. In the forecasting pipeline, date-only news is first mapped strictly after publication. Daily features contain mean embeddings, counts, coverage flags and event similarities.

# %%
mapped = pd.DataFrame({"date": pd.to_datetime(["2024-01-03", "2024-01-03", "2024-01-04", "2024-01-04"])})
daily = make_daily_clip_table(mapped, vectors, prompt_vectors)
assert daily.news_count.sum() == len(headlines)
display(daily[["date", "news_count", "has_news", "clip_000", "event_00"]])
print("Daily feature shape:", daily.shape)

# %% [markdown]
# ## 8. Limitations and next steps
# CLIP may conflate opposing events, miss financial terminology and truncate long inputs. Missing news is not evidence that no event occurred. Predictive value must be evaluated against price-only and count controls on chronological held-out data with training-only preprocessing. Continue with `clip.example.ipynb`.

# %% [markdown]
# ## 9. From a text encoder to a forecasting research project
# The API above demonstrates tokenization, frozen text embeddings, similarity and pooling. We then evaluated numerical models (including PatchTST, iTransformer, DLinear, TimeMixer and TimeXer), domain-specific CrudeBERT, financial FinBERT, semantic encoders including E5 and Qwen, and multiple fusion and gating designs. The final V6.4 keeps CLIP frozen and uses a numerical expert plus a gated news residual.
#
# The next cells read archived experimental metrics, rather than retraining every architecture on CPU. See the [research journey notebook](demo/GeoEnergy_Research_Journey.ipynb) for the full tables, paired plots, realized-move diagnostic and archived price forecasts. For the executable course forecasting example, open [clip.example.ipynb](clip.example.ipynb).

# %%
from pathlib import Path
import sys
from IPython.display import display
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if not (ROOT / "research_journey.py").exists():
    ROOT = ROOT.parent
assert (ROOT / "research_journey.py").exists(), "Open notebook inside the project root or demo folder."
sys.path.insert(0, str(ROOT))
import research_journey as journey
from v64_report import load_archive, verify_archive
evidence = journey.evidence(ROOT)
print(f"{len(evidence)} recorded evidence tables verified by SHA-256")
display(journey.matched_stages(evidence).round(6))
journey.plot_prior(evidence)
plt.show()

# %% [markdown]
# ## 10. Final model: evidence, not just architecture
# The final research question is whether headline content improves forecasts on matched origins beyond numerical information. The forest plot summarizes the exploratory 2024–2025 V6.4 evaluation. It computes the visualization directly from saved metric rows, with supplied paired pointwise confidence intervals. Positive values mean lower RMSE.

# %%
print(verify_archive(ROOT))
forecasts, scores, paired, protocol = load_archive(ROOT)
journey.plot_forest(scores)
plt.show()

