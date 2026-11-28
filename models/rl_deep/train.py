"""Train a PPO or DDPG circling agent on the same decision process as models/rl_fqi.

    python -m models.rl_deep.train --algorithm ppo [--features pairmotion] [--skip-oof]
    python -m models.rl_deep.train --algorithm ddpg

The videos, step observations, rewards, reviewed hard negatives, OOF check and outputs are the
same as for ``python -m models.rl_fqi.train``. Only the learning algorithm differs.
"""
import argparse

import torch

from models.common.annotated_negatives import DEFAULT_ANNOTATED_NEGATIVES
from models.rl_deep.ddpg import DDPGAgent
from models.rl_deep.ppo import PPOAgent
from models.rl_fqi.mdp import Reward
from models.rl_fqi.train import add_dataclass_arguments, common_arguments, run_training

FEATURES = ('pair', 'pairturns', 'pairmotion')
SUFFIX = {'pair': 'pose_pair', 'pairturns': 'turns', 'pairmotion': 'pairmotion'}
AGENTS = {'ppo': PPOAgent, 'ddpg': DDPGAgent}
NAMES = {algorithm: {f: f'rl_{algorithm}_{SUFFIX[f]}' for f in FEATURES} for algorithm in AGENTS}
TEXT = {
    'ppo': 'Online reinforcement learning with Proximal Policy Optimization (clipped policy gradient, GAE) on '
           'episodes replayed from the annotated training videos. ',
    'ddpg': 'Off-policy reinforcement learning with Deep Deterministic Policy Gradient on episodes replayed from '
            'the annotated training videos. The actor output a in [-1, 1] gives the circling probability '
            'sigmoid(4a) in training; prediction labels circling when a > 0. ',
}
TITLE = {'ppo': 'Circling RL agent (PPO)', 'ddpg': 'Circling RL agent (DDPG)'}


def train(algorithm, feature='pairmotion', config=None, reward=None, oof=True,
          annotated_negatives=DEFAULT_ANNOTATED_NEGATIVES, final=True):
    cls = AGENTS[algorithm]
    config, reward = config or cls.config_class(), reward or Reward()
    return run_training(NAMES[algorithm][feature], algorithm, TITLE[algorithm], TEXT[algorithm], feature,
                        lambda columns: cls(config, reward, columns), config, reward, oof, annotated_negatives, final)


def main():
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument('--algorithm', choices=sorted(AGENTS), default='ppo')
    known, _ = first.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', choices=sorted(AGENTS), required=True,
                        help='flags below are for this algorithm (default listing: ppo)')
    parser.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
    reward_keys = common_arguments(parser, NAMES[known.algorithm])
    cls = AGENTS[known.algorithm]
    config_keys = add_dataclass_arguments(parser, cls.config_class())
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config = cls.config_class(**{k: getattr(args, k) for k in config_keys})
    reward = Reward(**{k: getattr(args, k) for k in reward_keys})
    train(args.algorithm, args.features, config, reward, oof=not args.skip_oof,
          annotated_negatives=args.annotated_hard_negatives, final=not args.oof_only)


if __name__ == '__main__':
    main()
