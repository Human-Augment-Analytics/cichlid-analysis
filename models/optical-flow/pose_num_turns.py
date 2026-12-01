"""num_turns + direction from pre-computed pair-pose parquet (Method B).

For each event (`Start Frame`, `End Frame`), slices all pose rows whose
`FrameNum` falls in `[Start Frame, End Frame)` and estimates rotation via:
  1. Closest-pair selection per frame + adaptive proximity gate (rejects
     bystander pairs and single-fish dropout frames).
  2. Swap-invariant `2 * orbital_rad` axis unwrapping (`delta / (4 * pi)`),
     immune to 180-deg Fish-1 <-> Fish-2 TrackID swaps and ID transitions.
  3. Local angular-velocity dead-reckoning across short tracker dropouts
     (`3 < dt <= 45` frames), followed by the 3-tier quantization rule.

Sign convention (image coordinates, y-axis down): positive angular change in
`orbital_rad` = CW on screen; negative = CCW on screen.

Usage (from the repository root)
--------------------------------
    # All 8 videos -> single consolidated CSV:
    python models/optical-flow/pose_num_turns.py \
        --pose-dir ground_truth_annotations/data/pairs_raw \
        --annotations-dir ground_truth_annotations/finalized_annotations \
        --out outputs/optical-flow/num-turns/all_videos_num_turns.csv

    # Single event or single video:
    python models/optical-flow/pose_num_turns.py \
        --pose ground_truth_annotations/data/pairs_raw/0007_day05_vid_pairs.parquet \
        --annotations ground_truth_annotations/finalized_annotations/circling_annotations_vid0007-day5.csv \
        --event-id vid5-v07_d05_evt_0001
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

MAX_CONTINUOUS_GAP_FRAMES = 3
MAX_DEAD_RECKON_GAP_FRAMES = 45
PROXIMITY_FACTOR = 2.2
MIN_PROXIMITY_PX = 250.0

POSE_COLS = ['FrameNum', 'orbital_rad', 'centroid_distance_px']

VIDEO_SPECS = [
    ('vid0002',      '0002_vid_pairs.parquet',       'circling_annotations_vid0002.csv'),
    ('vid0007-day5', '0007_day05_vid_pairs.parquet', 'circling_annotations_vid0007-day5.csv'),
    ('vid0007-day6', '0007_day06_vid_pairs.parquet', 'circling_annotations_vid0007-day6.csv'),
    ('vid013',       '0013_vid_pairs.parquet',       'circling_annotations_vid013.csv'),
    ('vid0018',      '0018_vid_pairs.parquet',       'circling_annotations_vid0018.csv'),
    ('vid0028',      '0028_vid_pairs.parquet',       'circling_annotations_vid0028.csv'),
    ('vid0031',      '0031_vid_pairs.parquet',       'circling_annotations_vid0031.csv'),
    ('vid0037',      '0037_vid_pairs.parquet',       'circling_annotations_vid0037.csv'),
]

INPUT_COL_ALIASES = {
    'Behavior': 'Primary label/behavior',
    'Confidence/Notes': 'Annotator comments/notes',
    '2nd reviewer notes/comments': 'Reviewer comments/notes',
    '2nd reviewer comments/notes': 'Reviewer comments/notes',
}

CANONICAL_INPUT_COLS = [
    'VideoID',
    'EventID',
    'StartTime',
    'EndTime',
    'Start Frame',
    'End Frame',
    'Primary label/behavior',
    'Rotation direction',
    'No. of turns/circles',
    'Event Location',
    'Secondary label/behavior',
    'Annotator comments/notes',
    'Reviewer comments/notes',
]


# -----------------------------------------------------------------------------
# Quantization + classification (identical rules to sam2_num_turns.py)
# -----------------------------------------------------------------------------

def quantize_turns(raw: float) -> float:
    sign = 1.0 if raw >= 0 else -1.0
    a = abs(raw)
    i = math.floor(a)
    frac = a - i
    if frac >= 0.9:
        q = i + 1
    elif frac >= 0.5:
        q = i + 0.5
    else:
        q = i
    return sign * q


def is_circling(q: float, min_turns: float = 1.0) -> bool:
    return abs(q) >= min_turns


# -----------------------------------------------------------------------------
# Per-event prediction
# -----------------------------------------------------------------------------

def _unwrap_axis_with_dead_reckon(frames: np.ndarray,
                                  orbital_rad: np.ndarray) -> float:
    """Unwrap `2 * orbital_rad` along frame-ordered observations, using local
    median angular velocity to resolve 2*pi branch across short dropouts.

    Returns signed turns = (phi_u[-1] - phi_u[0]) / (4 * pi).
    """
    phi = 2.0 * orbital_rad
    dt_arr = np.diff(frames)
    raw_steps = (np.diff(phi) + np.pi) % (2.0 * np.pi) - np.pi

    cont_mask = (dt_arr > 0) & (dt_arr <= MAX_CONTINUOUS_GAP_FRAMES)
    cont_idx = np.flatnonzero(cont_mask)
    cont_rates = raw_steps[cont_mask] / dt_arr[cont_mask]

    phi_u = np.empty_like(phi)
    phi_u[0] = phi[0]
    for i in range(1, len(phi)):
        dt = int(dt_arr[i - 1])
        step_wrap = float(raw_steps[i - 1])
        if dt <= MAX_CONTINUOUS_GAP_FRAMES or dt > MAX_DEAD_RECKON_GAP_FRAMES or len(cont_rates) == 0:
            phi_u[i] = phi_u[i - 1] + step_wrap
        else:
            near = np.abs(cont_idx - (i - 1)) <= 30
            omega = float(np.median(cont_rates[near])) if near.any() else float(np.median(cont_rates))
            pred = phi_u[i - 1] + omega * dt
            phi_u[i] = phi[i] + 2.0 * np.pi * np.round((pred - phi[i]) / (2.0 * np.pi))

    return float((phi_u[-1] - phi_u[0]) / (4.0 * np.pi))


def predict_from_pose(df_pose: pd.DataFrame, start: int, end: int,
                      sign_is_cw: bool = True) -> dict:
    """Closest-pair swap-invariant unwrap of `orbital_rad` across `[start, end)`."""
    sub = df_pose[(df_pose['FrameNum'] >= start) & (df_pose['FrameNum'] < end)]
    if sub.empty:
        return dict(pred_num_turns=np.nan, pred_direction=None)

    closest = (sub.sort_values(['FrameNum', 'centroid_distance_px'])
                  .drop_duplicates('FrameNum'))
    if len(closest) < 2:
        return dict(pred_num_turns=np.nan, pred_direction=None)

    d_med = float(np.median(closest['centroid_distance_px'].to_numpy()))
    dist_thr = max(MIN_PROXIMITY_PX, PROXIMITY_FACTOR * d_med)
    active = closest[closest['centroid_distance_px'] <= dist_thr]
    if len(active) < 2:
        active = closest

    turns_signed = _unwrap_axis_with_dead_reckon(
        active['FrameNum'].to_numpy(),
        active['orbital_rad'].to_numpy(),
    )
    if not sign_is_cw:
        turns_signed = -turns_signed
    q = quantize_turns(turns_signed)
    direction = 'CW' if turns_signed > 0 else ('CCW' if turns_signed < 0 else 'NONE')

    return dict(
        pred_num_turns=float(abs(q)),
        pred_direction=direction,
        is_circling=is_circling(q),
    )


# -----------------------------------------------------------------------------
# Annotation loading & scoring
# -----------------------------------------------------------------------------

def load_annotations_df(ann_csv: Path, video_id: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(ann_csv)
    df.columns = [INPUT_COL_ALIASES.get(c.strip(), c.strip()) for c in df.columns]
    df = df.dropna(subset=['EventID', 'Start Frame', 'End Frame']).copy()
    df['Start Frame'] = df['Start Frame'].astype(int)
    df['End Frame'] = df['End Frame'].astype(int)
    df['Rotation direction'] = df['Rotation direction'].astype(str).str.strip()
    for col in CANONICAL_INPUT_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[CANONICAL_INPUT_COLS].reset_index(drop=True)
    if video_id is not None:
        df.insert(0, 'video_id', video_id)
    return df


def score_video(pose_parquet: Path, ann_csv: Path,
                video_id: str | None = None,
                event_id: str | None = None,
                sign_is_cw: bool = True,
                verbose: bool = True) -> pd.DataFrame:
    t0 = time.perf_counter()
    df_pose = pd.read_parquet(pose_parquet, columns=POSE_COLS)
    t_load = time.perf_counter() - t0
    if verbose:
        print(f'[load] {pose_parquet.name}  rows={len(df_pose)}  {t_load*1000:.0f} ms')

    gt_df = load_annotations_df(ann_csv, video_id=video_id)
    if event_id is not None:
        gt_df = gt_df[gt_df['EventID'].astype(str) == event_id].reset_index(drop=True)
        if gt_df.empty:
            raise ValueError(f'EventID {event_id!r} not found in {ann_csv}')

    pred_turns, pred_dirs = [], []
    t0 = time.perf_counter()
    for _, r in gt_df.iterrows():
        pred = predict_from_pose(df_pose, int(r['Start Frame']), int(r['End Frame']),
                                 sign_is_cw=sign_is_cw)
        pred_turns.append(pred['pred_num_turns'])
        pred_dirs.append(pred['pred_direction'])
        if verbose and event_id is not None:
            print(f"{r['EventID']}  GT={r['No. of turns/circles']} {r['Rotation direction']}  "
                  f"PRED={pred['pred_num_turns']} {pred['pred_direction']}")
    dt = time.perf_counter() - t0
    if verbose:
        tag = video_id or ann_csv.stem
        print(f'[score] {tag:<14s}  {len(gt_df):>3d} events in {dt*1000:5.0f} ms '
              f'({dt/max(1, len(gt_df))*1000:.1f} ms/event)')

    gt_df['pred_num_turns'] = pred_turns
    gt_df['pred_direction'] = pred_dirs
    return gt_df


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose',            type=Path, default=None,
                    help='Single-video pose parquet.')
    ap.add_argument('--annotations',     type=Path, default=None,
                    help='Single-video annotations CSV.')
    ap.add_argument('--video-id',        type=str,  default=None,
                    help='Optional video_id tag in single-video mode.')
    ap.add_argument('--event-id',        type=str,  default=None,
                    help='Score a single EventID (single-video mode).')
    ap.add_argument('--all-events',      action='store_true',
                    help='Score all events in --annotations (single-video mode).')
    ap.add_argument('--pose-dir',        type=Path, default=None,
                    help='Directory of *_pairs.parquet files for all-video batch run.')
    ap.add_argument('--annotations-dir', type=Path, default=None,
                    help='Directory of finalized circling_annotations_*.csv files.')
    ap.add_argument('--sign-is-cw',      dest='sign_is_cw', action='store_true', default=True)
    ap.add_argument('--sign-is-ccw',     dest='sign_is_cw', action='store_false')
    ap.add_argument('--out',             type=Path, default=None,
                    help='Output CSV path.')
    args = ap.parse_args()

    if args.pose_dir and args.annotations_dir:
        frames = []
        for vid_id, pq_name, ann_name in VIDEO_SPECS:
            pq_path = args.pose_dir / pq_name
            ann_path = args.annotations_dir / ann_name
            if not pq_path.exists() or not ann_path.exists():
                print(f'[skip] {vid_id}: missing {pq_path} or {ann_path}')
                continue
            frames.append(score_video(pq_path, ann_path, video_id=vid_id,
                                      sign_is_cw=args.sign_is_cw))
        out_df = pd.concat(frames, ignore_index=True)
    elif args.pose and args.annotations:
        if not args.event_id and not args.all_events:
            raise SystemExit('single-video mode requires --event-id or --all-events')
        out_df = score_video(args.pose, args.annotations, video_id=args.video_id,
                             event_id=args.event_id, sign_is_cw=args.sign_is_cw)
    else:
        raise SystemExit('pass (--pose-dir & --annotations-dir) or (--pose & --annotations)')

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out, index=False)
        print(f'wrote {args.out}  (rows={len(out_df)}, cols={len(out_df.columns)})')


if __name__ == '__main__':
    main()
