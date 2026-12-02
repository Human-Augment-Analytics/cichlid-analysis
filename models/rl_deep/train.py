"""Train a PPO or DDPG circling agent on the same decision process as models/rl_fqi.

    python -m models.rl_deep.train --algorithm ppo [--features pairmotion] [--skip-oof]
    python -m models.rl_deep.train --algorithm ddpg
    python -m models.rl_deep.train --algorithm nfqi [--network transformer]
    python -m models.rl_deep.train --algorithm dt

The videos, step observations, rewards, reviewed hard negatives, OOF check and outputs are the
same as for ``python -m models.rl_fqi.train``. Only the learning algorithm differs.
"""
import argparse

import torch

from models.common.annotated_negatives import DEFAULT_ANNOTATED_NEGATIVES
from models.rl_deep.ddpg import DDPGAgent
from models.rl_deep.dt import DecisionTransformerAgent
from models.rl_deep.nfqi import NeuralFQI
from models.rl_deep.ppo import PPOAgent
from models.rl_fqi.mdp import Reward
from models.rl_fqi.train import FQI_REWARD, add_dataclass_arguments, augment_options, common_arguments, run_training

BASES = {'pair': 'pose_pair', 'pairturns': 'turns', 'pairturnslive': 'turns_live', 'pairmotion': 'pairmotion'}
# '<base>flow' / '<base>flowdino': plus the computer-vision step columns (models/rl_fqi/features.py).
SUFFIX = {**BASES, **{f'{base}{cv}': f'{name}_{cv}' for base, name in BASES.items() for cv in ('flow', 'flowdino')}}
FEATURES = tuple(SUFFIX)
AGENTS = {'ppo': PPOAgent, 'ddpg': DDPGAgent, 'nfqi': NeuralFQI, 'dt': DecisionTransformerAgent}
# Neural FQI is the FQI agent with another regressor, so it keeps FQI's reward (no mismatch penalty).
REWARDS = {'nfqi': FQI_REWARD}
NAMES = {algorithm: {f: f'rl_{algorithm}_{SUFFIX[f]}' for f in FEATURES} for algorithm in AGENTS}
TEXT = {
    'ppo': 'Online reinforcement learning with Proximal Policy Optimization (clipped policy gradient, GAE) on '
           'episodes replayed from the annotated training videos. ',
    'ddpg': 'Off-policy reinforcement learning with Deep Deterministic Policy Gradient on episodes replayed from '
            'the annotated training videos. The actor output a in [-1, 1] gives the circling probability '
            'sigmoid(4a) in training; prediction labels circling when a > 0. ',
    'nfqi': 'Offline reinforcement learning (Neural Fitted Q-Iteration). Every annotated step is replayed with both '
            'actions in several (mode, duration) states, as for Boosted FQI, and one neural network (Q of both '
            'actions) is trained on the Bellman targets at each iteration. ',
    'dt': 'Offline reinforcement learning as sequence modelling (Decision Transformer). A causal transformer reads the '
          'last 64 steps (observation, previous label, return token) of offline trajectories (the annotation and '
          'copies with added span errors) and predicts each label. The return token is the discounted return minus '
          'that of the annotation, so prediction conditions on 0 (play as well as the annotation). ',
}
TITLE = {'ppo': 'Circling RL agent (PPO)', 'ddpg': 'Circling RL agent (DDPG)', 'nfqi': 'Circling RL agent (Neural FQI)',
         'dt': 'Circling RL agent (Decision Transformer)'}


def train(algorithm, feature='pairmotion', config=None, reward=None, oof=True,
          annotated_negatives=DEFAULT_ANNOTATED_NEGATIVES, final=True, name=None, augment=None):
    cls = AGENTS[algorithm]
    config, reward = config or cls.config_class(), reward or REWARDS.get(algorithm, Reward())
    return run_training(name or NAMES[algorithm][feature], algorithm, TITLE[algorithm], TEXT[algorithm], feature,
                        lambda columns: cls(config, reward, columns), config, reward, oof, annotated_negatives, final,
                        augment)


def main():
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument('--algorithm', choices=sorted(AGENTS), default='ppo')
    known, _ = first.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', choices=sorted(AGENTS), required=True,
                        help='flags below are for this algorithm (default listing: ppo)')
    parser.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
    reward_keys = common_arguments(parser, NAMES[known.algorithm], REWARDS.get(known.algorithm))
    cls = AGENTS[known.algorithm]
    config_keys = add_dataclass_arguments(parser, cls.config_class())
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config = cls.config_class(**{k: getattr(args, k) for k in config_keys})
    reward = Reward(**{k: getattr(args, k) for k in reward_keys})
    train(args.algorithm, args.features, config, reward, oof=not args.skip_oof,
          annotated_negatives=args.annotated_hard_negatives, final=not args.oof_only, name=args.name,
          augment=augment_options(args))


if __name__ == '__main__':
    main()
