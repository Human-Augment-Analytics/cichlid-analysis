"""Fixed-lag online decoding: per-frame circling scores -> labels, for live (real-time) detection.

Terms
-----
step
    15 consecutive frames (0.5 s), as for the RL agents (models/rl_fqi/mdp.py).
evidence
    The mean frame score of a step minus ``threshold``: positive favours circling.
lag
    ``lag_steps`` steps of later evidence that the decision for a step may use. With scores from causal
    features (each frame's score uses only frames up to it), a lag of 7 steps decides step t from frames up to
    15 t + 119, so every frame is labelled at most 4 s after it was recorded.

Decision rule
-------------
The label of step t is the first label of the sequence over steps t .. t + lag that maximizes
``sum(+evidence if circling, -evidence if not) - switch_cost * (label changes)``, counting the change from the
label already given to step t - 1. Labels once given are never changed. This is the online (fixed-lag) form of
Viterbi decoding with the RL agents' reward structure (step agreement and a cost for each span open or close).

Command line (after a frame model is trained and has scored the selected videos)
--------------------------------------------------------------------------------
    python -m models.common.live_decode xgboost_turns_live [--output-name NAME] [--lag-steps 7]

``threshold`` and ``switch_cost`` are selected on the model's own video-level out-of-fold scores
(outputs/<model>/oof_scores/, written by its training; its training videos only) by the mean of
(frame F1 + F1@50) / 2, and saved to outputs/<NAME>/live_decoder.json. The selected videos (CIRCLING_VIDEOS)
are then decoded from outputs/<model>/scores/ into outputs/predictions/<NAME>/<video>.csv (NAME: the model).
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

STEP = 15
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SWITCH_COSTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)


def step_scores(frame_scores, frame_count):
    """Mean score of each 15-frame step; frames without a score count as 0."""
    scores = np.zeros(-(-frame_count // STEP) * STEP)
    values = np.nan_to_num(np.asarray(frame_scores, dtype=np.float64)[:frame_count])
    scores[:len(values)] = values
    counts = np.full(len(scores) // STEP, STEP, dtype=np.float64)
    counts[-1] = frame_count - (len(counts) - 1) * STEP
    return scores.reshape(-1, STEP).sum(axis=1) / counts


def decode(step_score, threshold, switch_cost, lag_steps=7):
    """Online labels (0/1 per step) from step scores; see the module docstring."""
    evidence = (np.asarray(step_score, dtype=np.float64) - threshold).tolist()
    total = len(evidence)
    actions = np.zeros(total, dtype=np.int8)
    mode, cost = 0, float(switch_cost)
    for t in range(total):
        horizon = min(lag_steps, total - 1 - t)
        e = evidence[t + horizon]
        v1, v0 = e, -e
        for k in range(horizon - 1, -1, -1):
            e = evidence[t + k]
            v0, v1 = -e + max(v0, v1 - cost), e + max(v1, v0 - cost)
        q1 = v1 - (cost if mode == 0 else 0.0)
        q0 = v0 - (cost if mode == 1 else 0.0)
        mode = 1 if q1 > q0 else 0
        actions[t] = mode
    return actions


def grid():
    return [{'threshold': a, 'switch_cost': b} for a, b in itertools.product(THRESHOLDS, SWITCH_COSTS)]


def select(step_scores_by_video, score_settings):
    """The setting with the best mean of ``score_settings(video, actions)`` over the videos (ties: first)."""
    best, best_value, table = None, -np.inf, []
    for setting in grid():
        values = [score_settings(video, decode(s, **setting)) for video, s in step_scores_by_video.items()]
        value = float(np.mean(values))
        table.append({**setting, 'value': value})
        if value > best_value:
            best, best_value = setting, value
    return best, best_value, table


def frame_scores(path, frame_count):
    import polars as pl

    table = pl.read_parquet(path)
    out = np.zeros(frame_count)
    frames = table['FrameNum'].to_numpy()
    keep = frames < frame_count
    out[frames[keep]] = table['circling_score'].to_numpy()[keep]
    return out


def spans(actions, step_score, frame_count):
    """(start frame, end frame, mean step score) of each run of circling steps."""
    change = np.diff(np.r_[0, np.asarray(actions, dtype=np.int8), 0])
    first, last = np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1
    return [(int(a * STEP), int(min((b + 1) * STEP, frame_count) - 1), float(np.mean(step_score[a:b + 1])))
            for a, b in zip(first, last)]


def main():
    import polars as pl

    from evaluation.metrics import evaluate_video
    from models.common.config import OUTPUTS, VIDEOS, model_name, read_annotations, video_frames
    from models.logistic_regression.predict import FPS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='frame model folder in outputs/, e.g. xgboost_turns_live')
    parser.add_argument('--output-name', default=None, help='prediction folder name (default: the model)')
    parser.add_argument('--lag-steps', type=int, default=7)
    args = parser.parse_args()
    model_dir = OUTPUTS / model_name(args.model)
    oof_paths = sorted((model_dir / 'oof_scores').glob('*_scores.parquet'))
    if not oof_paths:
        raise SystemExit(f'{model_dir}/oof_scores is empty: train the model with its OOF span tuning first')
    train_videos = [p.name.removesuffix('_scores.parquet') for p in oof_paths]
    counts = video_frames(train_videos)
    truth = read_annotations(videos=train_videos)
    oof = {v: step_scores(frame_scores(p, counts[v]), counts[v]) for v, p in zip(train_videos, oof_paths)}

    def value(video, actions):
        r = evaluate_video([tuple(x) for x in truth[video]], [(a, b) for a, b, _ in spans(actions, oof[video],
                                                                                         counts[video])], counts[video])
        return (r['frame_f1'] + r['f1@50']) / 2

    best, best_value, table = None, -np.inf, []
    for setting in grid():
        mean = float(np.mean([value(v, decode(s, lag_steps=args.lag_steps, **setting)) for v, s in oof.items()]))
        table.append({**setting, 'oof_selection_score': mean})
        if mean > best_value:
            best, best_value = setting, mean
    name = args.output_name or model_name(args.model)
    (OUTPUTS / name).mkdir(parents=True, exist_ok=True)  # the frame model's own folder is not written to
    (OUTPUTS / name / 'live_decoder.json').write_text(json.dumps(
        {'model': model_name(args.model), 'selected': best, 'oof_selection_score': best_value,
         'lag_steps': args.lag_steps,
         'oof_videos': train_videos, 'grid': table}, indent=2) + '\n')
    print(f'Decoder on {len(train_videos)} OOF videos: {best} ((frame-F1 + F1@50) / 2 = {best_value:.3f})', flush=True)
    output_dir = OUTPUTS / 'predictions' / name
    output_dir.mkdir(parents=True, exist_ok=True)
    test_counts = video_frames(VIDEOS)
    for video, count in test_counts.items():
        path = model_dir / 'scores' / f'{video}_scores.parquet'
        if not path.exists():
            raise SystemExit(f'{path} not found: run python -m models.common.score {args.model} first')
        steps = step_scores(frame_scores(path, count), count)
        found = spans(decode(steps, lag_steps=args.lag_steps, **best), steps, count)
        pl.DataFrame({'VideoID': [video] * len(found), 'StartFrame': [a for a, _, _ in found],
                      'EndFrame': [b for _, b, _ in found],
                      'duration_seconds': [(b - a + 1) / FPS for a, b, _ in found],
                      'score': [c for _, _, c in found]},
                     schema={'VideoID': pl.String, 'StartFrame': pl.Int64, 'EndFrame': pl.Int64,
                             'duration_seconds': pl.Float64, 'score': pl.Float64}).write_csv(output_dir / f'{video}.csv')
        print(f'{video}: {len(found)} spans -> {output_dir / f"{video}.csv"}', flush=True)


if __name__ == '__main__':
    main()
