"""Train the circling segmentation agent with Boosted Fitted Q-Iteration (see fqi.py, mdp.py).

    python -m models.rl_fqi.train [--features pairmotion] [--skip-oof]

Unlike the frame models, the agent trains on complete videos (every selected video in
CIRCLING_VIDEOS), because its decisions depend on what it labelled before. The span rules are
part of the learned policy, so there is no post-processing to tune. With two or more videos,
a video-level out-of-fold (OOF) check first trains on all but some videos and evaluates
the held-out ones; it is a diagnostic and does not select anything.

The helpers here (``run_training``, ``add_dataclass_arguments``) are shared with the deep RL
agents in models/rl_deep.
"""
import argparse
import dataclasses
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np

from evaluation.metrics import evaluate_video
from models.common.annotated_negatives import DEFAULT_ANNOTATED_NEGATIVES, read_annotated_negatives
from models.common.config import FINALIZED_ANNOTATIONS, OUTPUTS, model_name, mstcn_workdir, read_annotations, \
    video_frames
from models.common.segments import load_meta
from models.rl_fqi.features import describe, step_observations
from models.rl_fqi.fqi import BoostedFQI, Config, Video
from models.rl_fqi.mdp import STEP, Reward

NAMES = {'pair': 'rl_fqi_pose_pair', 'pairturns': 'rl_fqi_turns', 'pairturnslive': 'rl_fqi_turns_live',
         'pairmotion': 'rl_fqi_pairmotion',
         'pairemb': 'rl_fqi_dinov2', 'pairvmae': 'rl_fqi_videomae', 'pairturnsvmae': 'rl_fqi_turns_videomae',
         'pairmotionemb': 'rl_fqi_pairmotion_dinov2', 'pairmotionvmae': 'rl_fqi_pairmotion_videomae'}
# Ablation on fold 1's training videos (video-level OOF, 2026-11-28): the IoU mismatch penalty lowered FQI's
# (frame-F1 + F1@50) / 2 from 0.794 to 0.694, so FQI trains without it. It raised DDPG's from 0.747 to 0.778,
# so the deep agents keep Reward()'s default of 10.
FQI_REWARD = Reward(mismatch_cost=0.0)
# Seed of the validation-video choice for early stopping (fixed in advance, as for the holdout).
VALIDATION_SEED = 42
METRICS = ('frame_precision', 'frame_recall', 'frame_f1', 'f1@10', 'f1@25', 'f1@50', 'edit_score')
MDP_TEXT = ('The agent labels each 15-frame step as circling or not. Its input is a {window}-frame look-ahead '
            'window of step features (the step and the next ones) and its previous label (mode: is a span open). '
            'Rewards: +step_reward for each step whose label matches the annotation and -step_reward for each that '
            'does not (both labels alike), -switch_cost for each span change (open or close), and +match_bonus / '
            '-mismatch_cost when a predicted span closes with frame IoU >= match_iou / below it. Predictions are '
            'the greedy policy over the whole video.')
FQI_TEXT = ('Offline reinforcement learning (Boosted Fitted Q-Iteration). Every annotated step is replayed with '
            'both actions in several (mode, duration) states, and a Q-function per action is grown by boosting '
            'XGBoost trees on the Bellman residual. ')


def load_videos(feature, annotations=FINALIZED_ANNOTATIONS, annotated_negatives=DEFAULT_ANNOTATED_NEGATIVES,
                videos=None):
    """The selected videos (CIRCLING_VIDEOS), or ``videos`` from their own prepared step cache."""
    spans = read_annotations(annotations, videos)
    counts = video_frames(sorted(spans))
    workdir = mstcn_workdir(videos)
    meta = load_meta(workdir, sorted(counts))
    negatives = read_annotated_negatives(annotated_negatives, counts)
    videos, columns = [], None
    for name, count in counts.items():
        obs, names = step_observations(workdir, name, feature, meta[name], count)
        if columns is not None and names != columns:
            raise ValueError(f'{name}: feature columns differ from the other videos')
        columns = names
        videos.append(Video.from_spans(name, obs, count, spans[name], negatives[name]))
    return videos, columns


def evaluate(agent, video):
    spans, _ = agent.predict_spans(video.obs, video.frame_count)
    result = evaluate_video([tuple(s) for s in video.spans.tolist()], [(s, e) for s, e, _ in spans],
                            video.frame_count)
    return {'video': video.name, **{key: result[key] for key in (*METRICS, 'gt_segments', 'pred_segments')}}


def summary(rows):
    out = {key: float(np.mean([row[key] for row in rows])) for key in METRICS}
    out['selection_score'] = (out['frame_f1'] + out['f1@50']) / 2
    return out


def video_folds(names, seed=42):
    shuffled = np.asarray(sorted(names))
    np.random.default_rng(seed).shuffle(shuffled)
    count = min(3, len(names))
    return [sorted(shuffled[i::count].tolist()) for i in range(count)]


def out_of_fold(videos, make_agent, prepare=lambda vs: vs):
    rows, folds = [], video_folds([v.name for v in videos])
    for index, held_out in enumerate(folds, 1):
        print(f'OOF fold {index}/{len(folds)}: held-out videos {held_out}', flush=True)
        train = [v for v in videos if v.name not in held_out]
        agent = make_agent().fit(prepare(train))
        rows += [evaluate(agent, v) for v in videos if v.name in held_out]
        print('  ' + ', '.join(f'{r["video"]}: frame-F1 {r["frame_f1"]:.3f}, F1@50 {r["f1@50"]:.3f}'
                               for r in rows[-len(held_out):]), flush=True)
    return {'folds': folds, 'videos': rows, 'mean': summary(rows)}


def write_report(output_dir, title, report):
    lines = [f'# {title}', '', report['method'], '',
             f'Training videos: {", ".join(report["videos"])}. Features: {report["description"]}.', '']
    for label, key in (('Video-level out-of-fold', 'oof'), ('Training videos (in-sample)', 'in_sample')):
        part = report.get(key)
        if not part:
            continue
        lines += [f'## {label}', '', '| Video | ' + ' | '.join(METRICS) + ' | GT spans | Predicted spans |',
                  '|---|' + '---:|' * (len(METRICS) + 2)]
        for row in part['videos']:
            lines.append(f'| {row["video"]} | ' + ' | '.join(f'{row[k]:.3f}' if k != 'edit_score'
                                                             else f'{row[k]:.1f}' for k in METRICS)
                         + f' | {row["gt_segments"]} | {row["pred_segments"]} |')
        mean = part['mean']
        lines += ['', f'Mean frame-F1 {mean["frame_f1"]:.3f}, F1@50 {mean["f1@50"]:.3f}, '
                      f'(frame-F1 + F1@50) / 2 = {mean["selection_score"]:.3f}.', '']
    (output_dir / 'report.md').write_text('\n'.join(lines))


def run_training(name, algorithm, title, method, feature, make_agent, config, reward, oof=True,
                 annotated_negatives=DEFAULT_ANNOTATED_NEGATIVES, final=True, augment=None):
    """Load the selected videos, optionally run the OOF check, fit, and write outputs/<name>/.

    ``final=False`` stops after the OOF check (to compare learners) and writes oof_metrics.json.
    ``augment``: keyword arguments of models.rl_fqi.augment.training_set (mirrored copies, empty stretches
    dropped), applied to the training videos of each OOF split and of the final fit; None leaves them as they are.
    """
    name = model_name(name)
    output_dir = OUTPUTS / name
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    videos, columns = load_videos(feature, annotated_negatives=annotated_negatives)
    print(f'{len(videos)} video(s), {sum(len(v.labels) for v in videos):,} steps of {STEP} frames, '
          f'{len(columns)} features', flush=True)
    report = {
        'model': title, 'algorithm': algorithm,
        'method': method + MDP_TEXT.format(window=config.window_steps * STEP),
        'features': feature, 'description': describe(feature), 'feature_columns': columns,
        'videos': [v.name for v in videos], 'step_frames': STEP, 'config': dataclasses.asdict(config),
        'reward': reward.as_dict(), 'annotations': str(FINALIZED_ANNOTATIONS),
        'annotated_negatives': {
            'source': str(annotated_negatives) if annotated_negatives is not None else None,
            'kept_steps': {v.name: int(v.reviewed.sum()) if v.reviewed is not None else 0 for v in videos},
            'use': 'steps overlapping a reviewed hard-negative interval are always in the training sample '
                   '(FQI: kept with weight 1; PPO/DDPG: episode start points); they are background in the '
                   'full-video labels either way'},
    }
    def prepare(train):
        if not augment:
            return train
        from models.rl_fqi.augment import describe as describe_pieces, training_set

        pieces = training_set(train, columns, **augment)
        print(describe_pieces(train, pieces), flush=True)
        return pieces

    report['augment'] = augment
    if oof and len(videos) >= 2:
        report['oof'] = out_of_fold(videos, lambda: make_agent(columns), prepare)
        print(f'OOF mean: {json.dumps(report["oof"]["mean"])}', flush=True)
    if not final:
        report['train_seconds'] = round(time.time() - started, 1)
        (output_dir / 'oof_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
        write_report(output_dir, f'{title}, {feature} (OOF only)', report)
        return report
    agent = make_agent(columns)
    validation = []
    if getattr(config, 'early_stop_patience', 0) > 0:
        # Early stopping: one training video, chosen by a fixed seed, is held out as the validation video.
        if len(videos) < 2:
            raise SystemExit('early stopping needs at least 2 training videos')
        name = random.Random(VALIDATION_SEED).choice(sorted(v.name for v in videos))
        validation = [v for v in videos if v.name == name]
        videos = [v for v in videos if v.name != name]
        report['validation_videos'] = [name]
    print(f'Final fit on {[v.name for v in videos]}', flush=True)
    monitor = monitor_videos(feature, columns, annotated_negatives, agent)
    extra = {key: value for key, value in (('monitor', monitor), ('validation', validation)) if value}
    agent = agent.fit(prepare(videos), **extra)
    joblib.dump({'agent': agent.state(), 'algorithm': algorithm, 'feature_set': feature,
                 'videos': [v.name for v in videos]}, output_dir / 'model.joblib')
    rows = [evaluate(agent, v) for v in videos]
    report['in_sample'] = {'videos': rows, 'mean': summary(rows)}
    report['history'] = agent.history
    report['monitor_videos'] = [v.name for v in monitor]
    report['early_stop'] = getattr(agent, 'early_stop', None)
    write_training_curve(output_dir, agent.history, [v.name for v in monitor])
    report['train_seconds'] = round(time.time() - started, 1)
    (output_dir / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    write_report(output_dir, f'{title}, {feature}', report)
    print(f'Wrote {output_dir} in {report["train_seconds"]:.0f} s', flush=True)
    return report


def monitor_videos(feature, columns, annotated_negatives, agent):
    """Held-out videos (CIRCLING_MONITOR_VIDEOS) whose loss the agent logs during training; [] if unset or unsupported.

    The loss on them is only printed and saved (training_curve.csv). Nothing is selected or stopped with it.
    """
    import inspect
    import os

    names = sorted({v.strip() for v in os.environ.get('CIRCLING_MONITOR_VIDEOS', '').split(',') if v.strip()})
    if not names or 'monitor' not in inspect.signature(agent.fit).parameters:
        return []
    videos, monitor_columns = load_videos(feature, annotated_negatives=annotated_negatives, videos=names)
    if monitor_columns != columns:
        raise ValueError(f'{names}: feature columns differ from the training videos')
    return videos


def write_training_curve(output_dir, history, monitor):
    """training_curve.csv and training_curve.png from the agent's logged loss rows (nothing if none)."""
    rows = [row for row in history if 'update' in row and 'loss' in row]
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    lines = [','.join(keys)] + [','.join('' if row.get(k) is None else f'{row[k]:.6g}' for k in keys) for row in rows]
    (output_dir / 'training_curve.csv').write_text('\n'.join(lines) + '\n')
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout='constrained')
    axis = figure.subplots()
    updates = [row['update'] for row in rows]
    labels = {'loss': 'training batches (running mean, dropout on)',
              'train_eval_loss': 'training videos (fixed windows)',
              'heldout_loss': f'held-out {", ".join(monitor)} (fixed windows)',
              'heldout_clean_loss': f'held-out {", ".join(monitor)}, annotation variant only',
              'validation_loss': 'validation video (early stopping)'}
    for key, label in labels.items():
        if any(row.get(key) is not None for row in rows):
            axis.plot(updates, [row.get(key) for row in rows], label=label, linewidth=1.5)
    axis.set(xlabel='update', ylabel='weighted cross-entropy', title=output_dir.name)
    axis.grid(color='#e5e7eb')
    axis.legend(frameon=False)
    figure.savefig(output_dir / 'training_curve.png', dpi=120)


def train(feature='pairmotion', config=None, reward=None, oof=True, annotated_negatives=DEFAULT_ANNOTATED_NEGATIVES,
          final=True, name=None, augment=None):
    config, reward = config or Config(), reward or FQI_REWARD
    return run_training(name or NAMES[feature], 'fqi', 'Circling RL agent (Boosted FQI)', FQI_TEXT, feature,
                        lambda columns: BoostedFQI(config, reward, columns), config, reward, oof,
                        annotated_negatives, final, augment)


def augment_options(args):
    """models.rl_fqi.augment.training_set keywords from the CLI flags; None when neither option is used."""
    if not args.mirror and not args.empty_margin and not args.augment_copies:
        return None
    return {'mirror': bool(args.mirror), 'margin_s': args.empty_margin, 'background_share': args.background_share,
            'chunk_s': args.background_chunk, 'copies': args.augment_copies, 'swap': args.augment_swap,
            'zoom': args.augment_zoom, 'speed': args.augment_speed, 'dropout': args.augment_dropout,
            'noise': args.augment_noise}


def add_dataclass_arguments(parser, instance, skip=()):
    """One --flag per scalar (number or string) field of a dataclass instance, defaulting to its value."""
    names = []
    for item in dataclasses.fields(instance):
        value = getattr(instance, item.name)
        if item.name in skip or isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        parser.add_argument('--' + item.name.replace('_', '-'), type=type(value), default=value)
        names.append(item.name)
    return names


def common_arguments(parser, names, reward=None):
    parser.add_argument('--features', choices=sorted(names), default='pairmotion',
                        help=', '.join(f'{k} -> {v}' for k, v in names.items()))
    parser.add_argument('--name', default=None, help='output name instead of the one --features gives '
                        '(for a variant, such as a jittered run; predict with the same --name)')
    oof = parser.add_mutually_exclusive_group()
    oof.add_argument('--skip-oof', action='store_true', help='skip the video-level out-of-fold check')
    oof.add_argument('--oof-only', action='store_true', help='run only the out-of-fold check (no final model)')
    parser.add_argument('--mirror', action='store_true', help='add a mirrored copy of each training video '
                        '(clockwise <-> anticlockwise; models/rl_fqi/augment.py)')
    parser.add_argument('--empty-margin', type=float, default=0.0, metavar='SECONDS',
                        help='train only on steps within this many seconds of circling or a reviewed hard negative, '
                             'plus --background-share of the rest (0: whole videos)')
    parser.add_argument('--background-share', type=float, default=0.05)
    parser.add_argument('--background-chunk', type=float, default=60.0, metavar='SECONDS')
    parser.add_argument('--augment-copies', type=int, default=0,
                        help='randomly transformed copies of every training video (models/rl_fqi/augment.py)')
    parser.add_argument('--augment-swap', type=float, default=0.0, help='probability of exchanging fish 1 and 2')
    parser.add_argument('--augment-zoom', type=float, default=0.0, help='pixel distances times exp(U(-z, z))')
    parser.add_argument('--augment-speed', type=float, default=0.0, help='playback speed exp(U(-s, s))')
    parser.add_argument('--augment-dropout', type=float, default=0.0, help='share of paired steps that start a '
                        'one-fish gap')
    parser.add_argument('--augment-noise', type=float, default=0.0, help='Gaussian noise, in column sds')
    negatives = parser.add_mutually_exclusive_group()
    negatives.add_argument('--annotated-hard-negatives', type=Path, default=DEFAULT_ANNOTATED_NEGATIVES)
    negatives.add_argument('--no-annotated-hard-negatives', action='store_const', const=None,
                           dest='annotated_hard_negatives')
    return add_dataclass_arguments(parser, reward or Reward())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    reward_keys = common_arguments(parser, NAMES, FQI_REWARD)
    config_keys = add_dataclass_arguments(parser, Config(), skip=('seed', 'max_random_duration'))
    args = parser.parse_args()
    config = Config(**{k: getattr(args, k) for k in config_keys})
    reward = Reward(**{k: getattr(args, k) for k in reward_keys})
    train(args.features, config, reward, oof=not args.skip_oof, annotated_negatives=args.annotated_hard_negatives,
          final=not args.oof_only, name=args.name, augment=augment_options(args))


if __name__ == '__main__':
    main()
