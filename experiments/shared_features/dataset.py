"""Frame-level, label-joined tables built from the shared pair-motion features.

Labels are attached here, never inside the reusable feature calculation.
One row per video frame that has at least one valid pair:

* closest valid pair's features (the input of the rule-based and XGBoost detectors),
* all-pair aggregates over the valid pairs of that frame (for logistic regression),
* closest-pair timeline windows (``tl_*``): 2, 4 and 8 s statistics of whichever
  valid pair is closest in each frame, rolled over the whole video. Unlike the
  pair-motion windows, they do not restart when a track ID breaks,
* ``label`` (1 inside an annotated circling span) and cleaning metadata.

A pair is valid when the rule-based cleaning keeps it (no mirror reflection, no
duplicate detection, no keypoint jump). Frames without a valid pair have no row;
detectors score them as not circling.

    uv run python -m experiments.shared_features.dataset --data-dir ~/Downloads
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering.pair_motion.angular_temporal import FPS, window_label
from feature_engineering.pair_motion.feature_groups import ALL_MODEL_FEATURES, FEATURE_GROUPS
from models.rule_based import circling_cleaning as cc

from models.xgboost import features as xgf

from .common import DATA_DIR, FEATURE_TABLE, MODEL_FRAMES, VIDEO_FRAMES, VIDEOS, frame_labels, read_spans

# (source column, statistic) pairs aggregated over all valid pairs in a frame.
AGGREGATES = [
    ("centroid_distance_bl", "min"),
    ("centroid_distance_bl", "mean"),
    ("abs_d_orbital_rad_s", "max"),
    ("abs_d_orbital_rad_s", "mean"),
    ("speed_mean_bl_s", "mean"),
    ("closing_speed_bl_s", "mean"),
    ("w4s_close_frac", "max"),
    ("w4s_orbit_turns_abs", "max"),
    ("w4s_mutual_facing_frac", "max"),
    ("w4s_abs_d_orbital_mean", "max"),
]
AGGREGATE_COLUMNS = [f"agg_{stat}_{column}" for column, stat in AGGREGATES] + ["agg_n_pairs"]
TIMELINE_SECONDS = (2.0, 4.0, 8.0)
TIMELINE_STATS = (
    "pair_frac",           # frames with any valid pair
    "close_frac",          # frames whose closest pair is within the proximity threshold
    "mutual_facing_frac",  # frames whose closest pair faces each other
    "orbit_turns",         # |net orbital rotation| of the closest pair while close, in turns
    "orbit_path_turns",    # total |orbital rotation| while close, in turns (ignores direction changes)
    "corotation_mean",     # mean corotation over close frames
    "distance_bl_mean",    # mean closest-pair distance in body lengths
)
TIMELINE_COLUMNS = [f"tl_{window_label(s)}_{stat}" for s in TIMELINE_SECONDS for stat in TIMELINE_STATS]
META_COLUMNS = [
    "VideoID", "FrameNum", "label", "TrackID_1", "TrackID_2", "pair_episode_id",
    "qc_bad_body_length", "qc_angular_rate_clipped",
]


def valid_pair_keys(data_dir: Path, video: str) -> pd.DataFrame:
    """FrameNum/TrackID pairs that survive the rule-based artifact cleaning."""
    fish_path, pairs_path = xgf.input_paths(data_dir, video)
    fish = xgf.flag_fish(pd.read_parquet(fish_path, columns=cc.FISH_COLS), video)
    pairs = pd.read_parquet(
        pairs_path,
        columns=["FrameNum", "TrackID_1", "TrackID_2", "centroid_distance_px"],
    )
    flagged = cc.flag_pairs(pairs, fish)
    return flagged.loc[flagged["keep"], ["FrameNum", "TrackID_1", "TrackID_2"]]


def timeline_features(closest: pd.DataFrame, frame_count: int) -> pd.DataFrame:
    """Centered windows over the closest valid pair of every frame (index: FrameNum).

    The pair may change from frame to frame, for example when a track ID breaks during an
    event; the windows ignore identity and keep accumulating, as the rule-based detector's
    inputs do (models/common/turns.py). Frames without a valid pair count as not close.
    The orbital rate is each pair's own derivative, so a pair switch adds no jump.
    """
    full = closest.reindex(pd.RangeIndex(frame_count))
    present = full["centroid_distance_bl"].notna().to_numpy()
    close = present & (full["proximity"].fillna(0).to_numpy(dtype=float) > 0)
    mutual = present & (full["mutual_facing"].fillna(0).to_numpy(dtype=float) > 0)
    step = np.where(close, np.nan_to_num(full["d_orbital_rad_s_clean"].to_numpy(dtype=float)), 0.0) / FPS
    corotation = full["corotation"].to_numpy(dtype=float)
    corotation_valid = close & np.isfinite(corotation)
    distance = full["centroid_distance_bl"].to_numpy(dtype=float)

    def rolled(values, length):
        return pd.Series(values, dtype="float64").rolling(length, center=True, min_periods=1).sum().to_numpy()

    out = {}
    for seconds in TIMELINE_SECONDS:
        length, label = int(round(seconds * FPS)), f"tl_{window_label(seconds)}"
        frames = rolled(np.ones(frame_count), length)  # fewer only at the video's ends
        corotation_count = rolled(corotation_valid.astype(float), length)
        pairs = rolled(present.astype(float), length)
        values = {
            "pair_frac": pairs / frames,
            "close_frac": rolled(close.astype(float), length) / frames,
            "mutual_facing_frac": rolled(mutual.astype(float), length) / frames,
            "orbit_turns": np.abs(rolled(step, length)) / (2 * np.pi),
            "orbit_path_turns": rolled(np.abs(step), length) / (2 * np.pi),
            "corotation_mean": np.where(corotation_count > 0, rolled(np.where(corotation_valid, corotation, 0.0), length)
                                        / np.maximum(corotation_count, 1), np.nan),
            "distance_bl_mean": np.where(pairs > 0, rolled(np.nan_to_num(distance), length) / np.maximum(pairs, 1), np.nan),
        }
        for stat in TIMELINE_STATS:
            out[f"{label}_{stat}"] = values[stat].astype(np.float32)
    return pd.DataFrame(out, index=pd.RangeIndex(frame_count, name="FrameNum"))


def build_video_frames(features: pd.DataFrame, keys: pd.DataFrame, video: str, spans) -> pd.DataFrame:
    rows = features.loc[features["day_label"] == video].copy()
    rows = rows.merge(keys, on=["FrameNum", "TrackID_1", "TrackID_2"], how="inner", validate="many_to_one")
    for column in ALL_MODEL_FEATURES:
        if rows[column].dtype == "boolean" or rows[column].dtype == bool:
            rows[column] = rows[column].astype("float32")
    rows = rows.sort_values(["FrameNum", "centroid_distance_px"], kind="mergesort")

    grouped = rows.groupby("FrameNum", sort=True)
    aggregates = {"agg_n_pairs": grouped.size().astype("float32")}
    for column, stat in AGGREGATES:
        aggregates[f"agg_{stat}_{column}"] = grouped[column].agg(stat).astype("float32")
    aggregate_table = pd.DataFrame(aggregates)

    closest = rows.drop_duplicates("FrameNum", keep="first").set_index("FrameNum")
    out = closest[
        ["TrackID_1", "TrackID_2", "pair_episode_id", "qc_bad_body_length", "qc_angular_rate_clipped"]
        + ALL_MODEL_FEATURES
    ].astype({column: "float32" for column in ALL_MODEL_FEATURES})
    out = out.join(aggregate_table)
    out = out.join(timeline_features(closest, VIDEO_FRAMES[video]))
    labels = frame_labels(VIDEO_FRAMES[video], spans[video])
    out.insert(0, "label", labels[out.index.to_numpy()])
    out.insert(0, "VideoID", video)
    return out.reset_index()[META_COLUMNS + ALL_MODEL_FEATURES + AGGREGATE_COLUMNS + TIMELINE_COLUMNS]


def build_model_frames(data_dir: Path, feature_table: Path = FEATURE_TABLE) -> pd.DataFrame:
    spans = read_spans()
    parts = []
    for video in VIDEOS:
        print(f"Building frame table: {video}", flush=True)
        features = pd.read_parquet(feature_table, filters=[("day_label", "==", video)])  # one video in memory
        parts.append(build_video_frames(features, valid_pair_keys(data_dir, video), video, spans))
    return pd.concat(parts, ignore_index=True)


def load_model_frames(path: Path = MODEL_FRAMES) -> pd.DataFrame:
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--features", type=Path, default=FEATURE_TABLE)
    parser.add_argument("--out", type=Path, default=MODEL_FRAMES)
    args = parser.parse_args()
    table = build_model_frames(args.data_dir, args.features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    summary = table.groupby("VideoID").agg(frames=("FrameNum", "size"), positive=("label", "sum"))
    print(summary)
    print(f"Feature groups: { {k: len(v) for k, v in FEATURE_GROUPS.items()} }")
    print(f"Wrote {args.out} ({len(table):,} rows, {table.shape[1]} columns)")


if __name__ == "__main__":
    main()
