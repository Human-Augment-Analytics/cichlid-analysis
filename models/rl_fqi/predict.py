"""Run a trained agent's greedy policy over the selected videos (CIRCLING_VIDEOS).

    python -m models.rl_fqi.predict [--features pairmotion]

Writes outputs/predictions/<name>/<video>.csv (VideoID, StartFrame, EndFrame, duration_seconds,
score) and the per-step actions to outputs/<name>/rollouts/<video>.parquet. ``score`` is the
logistic of the mean action preference (FQI: Q(circling) - Q(background)) over the span's steps.
The same code serves the PPO and DDPG agents of models/rl_deep.
"""
import argparse
import importlib
from pathlib import Path

import joblib
import polars as pl

from models.common.config import OUTPUTS, model_name, mstcn_workdir, video_frames
from models.common.segments import load_meta
from models.logistic_regression.predict import FPS
from models.rl_fqi.features import step_observations
from models.rl_fqi.train import NAMES

AGENTS = {'fqi': 'models.rl_fqi.fqi:BoostedFQI', 'ppo': 'models.rl_deep.ppo:PPOAgent',
          'ddpg': 'models.rl_deep.ddpg:DDPGAgent', 'nfqi': 'models.rl_deep.nfqi:NeuralFQI',
          'dt': 'models.rl_deep.dt:DecisionTransformerAgent'}


def load_agent(saved):
    module, cls = AGENTS[saved.get('algorithm', 'fqi')].split(':')
    return getattr(importlib.import_module(module), cls).from_state(saved['agent'])


def predict(feature='pairmotion', output_dir=None, names=NAMES, train_module='models.rl_fqi.train', name=None):
    name = model_name(name or names[feature])
    path = OUTPUTS / name / 'model.joblib'
    if not path.exists():
        raise SystemExit(f'{path} not found: run `python -m {train_module} --features {feature}` first')
    saved = joblib.load(path)
    agent = load_agent(saved)
    counts = video_frames()
    workdir = mstcn_workdir()
    meta = load_meta(workdir, sorted(counts))
    output_dir = Path(output_dir or OUTPUTS / 'predictions' / name)
    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts = OUTPUTS / name / 'rollouts'
    rollouts.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob('*.csv'):
        if stale.stem not in counts:
            stale.unlink()
    paths = []
    for video, count in counts.items():
        obs, columns = step_observations(workdir, video, saved['feature_set'], meta[video], count)
        if columns != agent.columns:
            raise ValueError(f'{video}: feature columns differ from the trained model')
        spans, rollout = agent.predict_spans(obs, count)
        pl.DataFrame(rollout).with_row_index('step').write_parquet(rollouts / f'{video}.parquet')
        table = pl.DataFrame({'VideoID': [video] * len(spans), 'StartFrame': [s for s, _, _ in spans],
                              'EndFrame': [e for _, e, _ in spans],
                              'duration_seconds': [(e - s + 1) / FPS for s, e, _ in spans],
                              'score': [c for _, _, c in spans]},
                             schema={'VideoID': pl.String, 'StartFrame': pl.Int64, 'EndFrame': pl.Int64,
                                     'duration_seconds': pl.Float64, 'score': pl.Float64})
        target = output_dir / f'{video}.csv'
        table.write_csv(target)
        print(f'{video}: {len(spans)} spans -> {target}', flush=True)
        paths.append(target)
    return paths


def main(names=NAMES, train_module='models.rl_fqi.train'):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--features', choices=sorted(names), default='pairmotion')
    parser.add_argument('--output-dir', type=Path, default=None, help='default outputs/predictions/<name>')
    parser.add_argument('--name', default=None, help='the --name the model was trained with, if any')
    args = parser.parse_args()
    predict(args.features, args.output_dir, names, train_module, args.name)


if __name__ == '__main__':
    main()
