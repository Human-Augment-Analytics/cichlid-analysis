"""Modal copy of outputs/rl_selection/codex_loop/bench.py (same proxy and checks). BENCH_ROOT holds cache/ (step
observations, spans, frame counts, video meta) and runs/; no pose data is read; the default device is CUDA.

Fixed benchmark for the Codex loop (Codex cannot edit this file): one rl_deep agent spec on the cheap proxy.

    python bench.py --code WORKTREE --spec SPEC.json --out RESULT.json [--seed-offset 1]

Proxy: video-level OOF on fold 1's training videos (3 splits, 2 held-out videos each; 0031_vid and the 0028_vid
holdout are never used), feature set pairturnslive (causal), score = mean F1@50 over the 6 held-out videos, as
models/rl_fqi/train.evaluate scores them (evaluation.metrics.evaluate_video on the merged annotated spans).

Fixed rules, checked here:
- training videos always get the mirrored copies and the empty-interval filter (models/rl_fqi/augment.py); the spec
  may tune margin_s (10..300 s), background_share (0..0.5) and chunk_s, not turn them off;
- the agent's window_steps (look-ahead), if it has one, is at most 8 steps (4 s);
- live causality: on every held-out video, rolling out on the prefix of steps 0 .. t + 7 must give the same labels
  for steps 0 .. t as the full rollout (3 values of t per video). A failure invalidates the result.
Spec JSON: {"name": str, "algorithm": one of models.rl_deep.train.AGENTS, "flags": [CLI flags of that algorithm
and of the reward], "augment": {"margin_s": .., "background_share": .., "chunk_s": ..}, "hypothesis": str}
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MAIN = Path(os.environ['BENCH_ROOT'])
VIDEOS = ['0007_vid', '0037_vid', 'vid3-v13_d13', 'vid5-v07_d05', 'vid6-v18_d18', 'vid7-v02_d00']
CACHE = MAIN / 'cache'  # step observations, spans, frame counts, video meta
FEATURE = 'pairturnslive'
MAX_WINDOW = 8

parser = argparse.ArgumentParser()
parser.add_argument('--code', type=Path, required=True)
parser.add_argument('--spec', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--seed-offset', type=int, default=0)
args = parser.parse_args()
spec = json.loads(args.spec.read_text())
name = spec['name'] + (f'_seed{args.seed_offset}' if args.seed_offset else '')
run_dir = MAIN / 'runs' / name
run_dir.mkdir(parents=True, exist_ok=True)
for item in ('finalized_spans.csv', 'video_frames.json', 'rl_fqi_steps', 'mstcn_dlc2action'):
    if not (run_dir / item).exists():
        subprocess.run(['cp', '-R', str(CACHE / item), str(run_dir / item)], check=True)
(MAIN / 'no_pose_data').mkdir(exist_ok=True)
os.environ.update({'CIRCLING_OUTPUTS': str(run_dir), 'CIRCLING_DATA_DIR': str(MAIN / 'no_pose_data'),
                   'CIRCLING_GROUND_TRUTH': str(run_dir / 'finalized_spans.csv'), 'CIRCLING_LABELS': 'ground_truth',
                   'CIRCLING_HARD_NEGATIVES': '0', 'CIRCLING_VIDEOS': ','.join(VIDEOS), 'PYTHONUNBUFFERED': '1'})
os.environ.setdefault('RL_DEVICE', 'cuda')
sys.path.insert(0, str(args.code))
os.chdir(args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evaluation.metrics import evaluate_video  # noqa: E402
from models.rl_deep.train import AGENTS, REWARDS  # noqa: E402
from models.rl_fqi.augment import describe, training_set  # noqa: E402
from models.rl_fqi.mdp import Reward  # noqa: E402
from models.rl_fqi.train import add_dataclass_arguments, load_videos, video_folds  # noqa: E402

torch.set_num_threads(int(os.environ.get('BENCH_THREADS', '3')))
cls = AGENTS[spec['algorithm']]
flag_parser = argparse.ArgumentParser(prog=spec['algorithm'])
config_keys = add_dataclass_arguments(flag_parser, cls.config_class())
reward_keys = add_dataclass_arguments(flag_parser, REWARDS.get(spec['algorithm'], Reward()))
flags = flag_parser.parse_args(spec.get('flags', []))
config = cls.config_class(**{k: getattr(flags, k) for k in config_keys})
reward = Reward(**{k: getattr(flags, k) for k in reward_keys})
if args.seed_offset and hasattr(config, 'seed'):
    config.seed += args.seed_offset
if getattr(config, 'window_steps', 0) > MAX_WINDOW:
    raise SystemExit(f'window_steps {config.window_steps} > {MAX_WINDOW}: more than 4 s of look-ahead')
augment = {'margin_s': 30.0, 'background_share': 0.05, 'chunk_s': 60.0, **spec.get('augment', {}), 'mirror': True}
if not (10 <= augment['margin_s'] <= 300 and 0 <= augment['background_share'] <= 0.5 and augment['chunk_s'] >= 10):
    raise SystemExit(f'augment out of range: {augment}')

started = time.time()
videos, columns = load_videos(FEATURE)
rows, causality = [], []
for index, held_out in enumerate(video_folds([v.name for v in videos]), 1):
    train = [v for v in videos if v.name not in held_out]
    pieces = training_set(train, columns, seed=index, **augment)
    print(f'split {index}: held out {held_out}; {describe(train, pieces)}', flush=True)
    agent = cls(config, reward, columns).fit(pieces)
    for video in (v for v in videos if v.name in held_out):
        spans, rollout = agent.predict_spans(video.obs, video.frame_count)
        result = evaluate_video([tuple(s) for s in video.spans.tolist()], [(s, e) for s, e, *_ in spans],
                                video.frame_count)
        rows.append({'video': video.name, 'f1@50': result['f1@50'], 'frame_f1': result['frame_f1'],
                     'frame_precision': result['frame_precision'], 'frame_recall': result['frame_recall'],
                     'gt_segments': result['gt_segments'], 'pred_segments': result['pred_segments']})
        actions = np.asarray(rollout['action'])
        for t in (len(actions) // 4, len(actions) // 2, 3 * len(actions) // 4):
            _, prefix = agent.predict_spans(video.obs[:t + MAX_WINDOW], (t + MAX_WINDOW) * 15)
            same = bool(np.array_equal(np.asarray(prefix['action'])[:t + 1], actions[:t + 1]))
            causality.append({'video': video.name, 't': int(t), 'same': same})
        print(f'  {video.name}: F1@50 {result["f1@50"]:.3f}, frame-F1 {result["frame_f1"]:.3f}', flush=True)
mean = {k: float(np.mean([r[k] for r in rows])) for k in ('f1@50', 'frame_f1', 'frame_precision', 'frame_recall')}
causal = all(c['same'] for c in causality)
commit = subprocess.run(['git', '-C', str(args.code), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
out = {'name': name, 'spec': spec, 'seed_offset': args.seed_offset, 'commit': commit, 'augment': augment,
       'config': {k: getattr(config, k) for k in config_keys}, 'mean': mean, 'videos': rows, 'causal': causal,
       'causality_checks': causality, 'minutes': round((time.time() - started) / 60, 1)}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(out, indent=2) + '\n')
print(f'RESULT {name}: F1@50 {mean["f1@50"]:.4f} (frame-F1 {mean["frame_f1"]:.4f}), causal {causal}, '
      f'{out["minutes"]} min', flush=True)
shutil.rmtree(run_dir / 'rl_fqi_steps', ignore_errors=True)  # a per-run copy; the cache stays in CACHE
