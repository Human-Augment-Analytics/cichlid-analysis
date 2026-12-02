"""Run a trained PPO or DDPG agent over the selected videos (CIRCLING_VIDEOS).

    python -m models.rl_deep.predict --algorithm ppo [--features pairmotion]

Same outputs as models/rl_fqi/predict.py: outputs/predictions/<name>/<video>.csv with a span
``score`` (PPO: the logistic of the mean logit difference; DDPG: of the mean actor output).
"""
import argparse
from pathlib import Path

from models.rl_deep.train import FEATURES, NAMES
from models.rl_fqi.predict import predict

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', choices=sorted(NAMES), required=True)
    parser.add_argument('--features', choices=FEATURES, default='pairmotion')
    parser.add_argument('--output-dir', type=Path, default=None, help='default outputs/predictions/<name>')
    parser.add_argument('--name', default=None, help='the --name the model was trained with, if any')
    args = parser.parse_args()
    predict(args.features, args.output_dir, NAMES[args.algorithm], 'models.rl_deep.train', args.name)
