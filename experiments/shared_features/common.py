"""Paths, labels and postprocessing shared by the shared-feature experiments."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from evaluation.metrics import evaluate_video, merge, summarize
from models.rule_based.circling_cleaning import default_data_dir
from models.xgboost.features import GROUND_TRUTH, frame_counts, frame_labels, read_spans, selected_videos
from models.xgboost.postprocess import VOTE_FRACTION, majority_vote_fraction

ROOT = Path(__file__).resolve().parents[2]
# CIRCLING_OUTPUTS keeps a run with other videos (CIRCLING_VIDEOS) apart from the default two-video run.
OUTPUTS = Path(os.environ.get("CIRCLING_OUTPUTS") or ROOT / "outputs").resolve()
FEATURE_TABLE = OUTPUTS / "pair_motion/pair_features_frame.parquet"
EXPERIMENT_DIR = OUTPUTS / "experiments"
MODEL_FRAMES = EXPERIMENT_DIR / "model_frames.parquet"
PREDICTION_ROOT = OUTPUTS / "predictions"
DATA_DIR = Path(os.environ.get("CIRCLING_DATA_DIR") or default_data_dir(ROOT))
VIDEOS = selected_videos()  # default ["0028_vid", "0031_vid"]
VIDEO_FRAMES = frame_counts(VIDEOS, DATA_DIR)
SEED = 42

__all__ = [
    "DATA_DIR", "EXPERIMENT_DIR", "FEATURE_TABLE", "GROUND_TRUTH", "MODEL_FRAMES", "PREDICTION_ROOT", "ROOT",
    "SEED", "VIDEOS", "VIDEO_FRAMES", "VOTE_FRACTION", "evaluate_video", "frame_labels",
    "majority_vote_fraction", "merge", "positive_spans", "read_spans", "summarize",
    "merge_gaps", "scores_to_spans", "smooth_scores", "spans_from_positive",
]
FPS = 30


def positive_spans(mask) -> list[tuple[int, int]]:
    """Contiguous True runs as inclusive (start, end) frame ranges."""
    padded = np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def smooth_scores(scores, seconds: float = 0.0) -> np.ndarray:
    """Centered moving mean of per-frame scores (missing scores count as 0); 0 s returns them unchanged."""
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
    length = int(round(seconds * FPS))
    if length <= 1:
        return scores
    starts = np.maximum(0, np.arange(len(scores)) - length // 2)
    ends = np.minimum(len(scores), starts + length)
    starts = np.maximum(0, ends - length)
    cumulative = np.r_[0.0, np.cumsum(scores)]
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def merge_gaps(spans, max_gap: int = 0) -> list[tuple[int, int]]:
    """Join consecutive inclusive spans separated by at most ``max_gap`` frames."""
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def spans_from_positive(positive, vote: bool = True) -> list[tuple[int, int]]:
    """Spans of a boolean frame mask, after the centered 30-frame majority vote."""
    if vote:
        positive = majority_vote_fraction(np.asarray(positive, dtype=float), threshold=0.5) >= VOTE_FRACTION
    return positive_spans(positive)


def scores_to_spans(scores, threshold: float, min_length: int = 0, vote: bool = True,
                    merge_gap: int = 0, smooth: float = 0.0):
    """Smooth, threshold and majority-vote per-frame scores, join short gaps, then drop short spans.

    The defaults (no smoothing, no gap merging) reproduce the original postprocessing.
    Minimum length is applied after merging, so joined pieces can pass it together.
    """
    positive = smooth_scores(scores, smooth) >= threshold
    spans = merge_gaps(spans_from_positive(positive, vote), merge_gap)
    return [(s, e) for s, e in spans if e - s + 1 >= min_length]
