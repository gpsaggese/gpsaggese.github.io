"""Public tutorial API for frozen CLIP and chronological energy forecasting.

The original benchmark remains in forecast_utils and clip_features. Importing
this module does not download model weights or execute an experiment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from clip_features import MODEL_ID, encode_texts, make_daily_clip_table
from forecast_utils import (
    EVENT_PROMPTS, PRICE_FEATURES, align_date_only_news,
    attach_daily_news_features, make_price_features, metrics,
    split_chronologically, tune_ridge,
)


def load_clip(*, cache_dir: str | Path = '.cache/huggingface',
              device: str | None = None):
    """Load the assigned frozen CLIP checkpoint and return model, processor, device."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    processor = CLIPProcessor.from_pretrained(MODEL_ID, cache_dir=str(cache_dir))
    model = CLIPModel.from_pretrained(MODEL_ID, cache_dir=str(cache_dir)).to(device)
    model.requires_grad_(False)
    model.eval()
    return model, processor, device


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return pairwise cosine similarities for finite, nonzero row vectors."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError('Expected two matrices with equal embedding dimensions')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Embeddings must be finite')
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    if np.any(an == 0) or np.any(bn == 0):
        raise ValueError('Cosine similarity is undefined for zero vectors')
    return (a / an[:, None]) @ (b / bn[:, None]).T


def build_forecast_frame(prices: pd.DataFrame, news: pd.DataFrame,
                         embeddings: np.ndarray, prompts: np.ndarray) -> pd.DataFrame:
    """Join price features and strictly prior-date news on common origins.

    The caller supplies the desired evaluation period and source coverage.
    Embeddings must follow the original news row order.
    """
    vectors = np.asarray(embeddings)
    if vectors.ndim != 2 or len(vectors) != len(news):
        raise ValueError('One embedding per original news row is required')
    if not np.isfinite(vectors).all() or not np.isfinite(prompts).all():
        raise ValueError('Embeddings must be finite')
    frame = make_price_features(prices)
    mapped = align_date_only_news(news, frame.date)
    daily = make_daily_clip_table(mapped, vectors[mapped.headline_index.to_numpy(dtype=int)], prompts)
    return attach_daily_news_features(frame, daily)


def evaluate_forecasts(frame: pd.DataFrame, *, include_shuffle: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit price, count and CLIP Ridge controls on chronological training rows.

    Returns test metrics and aligned predictions. This is the original
    next-observation tutorial protocol, not the final annual gated experiment.
    """
    parts = split_chronologically(frame)
    train, test = parts['train'], parts['test']
    y = test.target_next_return.to_numpy()
    mean = float(train.target_next_return.mean())
    counts = ['news_count', 'has_news']
    vectors = [c for c in frame if c.startswith('clip_')]
    events = [c for c in frame if c.startswith('event_')]
    if not vectors or not set(counts).issubset(frame.columns):
        raise ValueError('Expected a frame with daily CLIP and count features')
    predictions = test[['date', 'target_date', 'target_next_return']].copy()
    predictions['zero'] = 0.0
    predictions['train_mean'] = mean
    for name, cols in [('price_ridge', None), ('counts_ridge', counts),
                       ('clip_ridge', counts + vectors),
                       ('clip_events_ridge', counts + vectors + events)]:
        fitted = tune_ridge(train, clip_cols=cols)
        predictions[name] = fitted.predict(test)
        if include_shuffle and name == 'clip_events_ridge':
            from course_diagnostics import shuffled_predictions
            predictions['shuffled_clip_events_ridge'] = shuffled_predictions(
                train, test, fitted.best_estimator_
            )
    rows = []
    for name in predictions.columns[3:]:
        p = predictions[name].to_numpy()
        rows.append({'model': name, 'n': len(y), **metrics(y, p, reference_mean=mean),
                     'mae': float(np.mean(np.abs(y - p)))})
    return pd.DataFrame(rows), predictions

