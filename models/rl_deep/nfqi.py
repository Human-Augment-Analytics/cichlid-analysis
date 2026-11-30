"""Neural Fitted Q-Iteration: the FQI agent of models/rl_fqi with a neural network Q-function.

The training data and rounds are those of the Boosted FQI agent (``fqi.FittedQIteration``):
counterfactual transitions of every kept annotated step in several (mode, duration) states and
under both actions, then the states that the greedy policy visits, and the same span-boundary
jitter. Only the regressor differs. One network (an MLP or a transformer over the look-ahead
window, models/rl_deep/networks.py) gives Q(s, 0) and Q(s, 1). Each FQI iteration computes the
targets ``r + gamma * max_a' Q(s', a')`` with the network as it is at the start of the iteration,
then trains the network on them for ``epochs_per_iteration`` passes of weighted squared error. It
keeps its weights and the optimizer state from one iteration to the next (warm start), as in
Neural Fitted Q Iteration (Riedmiller, 2005), but with Adam on minibatches.

``mode_encoding`` sets how the network gets the mode. 'input': the mode is the last input value and
the network has 2 outputs, Q(s, 0) and Q(s, 1). 'heads': the network sees the window only and has
4 outputs, Q[mode, action]; the mode selects 2 of them. Opening and closing a span cost
``switch_cost``, so Q changes by about that much with the mode: with 'heads' the output layer holds
the difference, and the network does not have to learn it from one of several hundred inputs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from models.rl_deep.base import DeepAgent, device
from models.rl_fqi.fqi import FittedQIteration


@dataclass
class NFQIConfig:
    gamma: float = 0.95
    iterations: int = 50
    rounds: int = 2
    refine_iterations: int = 20
    epochs_per_iteration: int = 1
    minibatch: int = 2048
    learning_rate: float = 1e-3
    max_grad_norm: float = 10.0
    mode_encoding: str = 'input'  # or 'heads' (see above)
    network: str = 'mlp'  # or 'transformer' (models/rl_deep/networks.py)
    hidden: int = 256  # MLP hidden width
    token_width: int = 128  # transformer token width
    heads: int = 4
    blocks: int = 2
    random_states: int = 2
    max_random_duration: int = 384
    window_steps: int = 4
    near_steps: int = 120
    background_keep: float = 0.2
    # Augmentation as for Boosted FQI (fqi.Config.jitter_frames): sd in frames, at most mdp.JITTER_LIMIT.
    jitter_frames: int = 0
    seed: int = 42


def torch_arange(x):
    import torch

    return torch.arange(len(x), device=x.device)


class NeuralFQI(FittedQIteration, DeepAgent):
    config_class = NFQIConfig
    algorithm = 'nfqi'

    def networks(self):
        if self.config.mode_encoding == 'heads':
            return {'q': self.network(4, extra=0)}
        if self.config.mode_encoding != 'input':
            raise ValueError(f'unknown mode_encoding {self.config.mode_encoding!r} (input or heads)')
        return {'q': self.network(2)}

    def preferences(self, x):
        """Q(s, 0) and Q(s, 1) of inputs ``x`` (the window, then the mode)."""
        if self.config.mode_encoding == 'input':
            return self.nets['q'](x)
        q = self.nets['q'](x[:, :-1]).view(len(x), 2, 2)
        return q[torch_arange(x), x[:, -1].long()]

    def training_inputs(self, videos):
        import torch

        obs = self.prepare(videos)
        self.optimizer = torch.optim.Adam(self.nets['q'].parameters(), lr=self.config.learning_rate)
        return [replace(video, obs=o) for video, o in zip(videos, obs)]

    def input_table(self, obs):
        return self.normalized_table(obs)

    def q_values(self, x, chunk=32768):
        import torch

        with torch.no_grad():
            return torch.cat([self.preferences(x[i:i + chunk]) for i in range(0, len(x), chunk)])

    def fit_batch(self, batch, iterations, label):
        import torch

        cfg, dev, net = self.config, device(), self.nets['q']

        def tensor(key):  # windows past the video end are NaN in the batch: 0 is the training mean
            return torch.from_numpy(np.nan_to_num(batch[key]).astype(np.float32)).to(dev)

        x, nexts, r = tensor('x'), [tensor('xn0'), tensor('xn1')], tensor('r')
        alive = 1 - tensor('done')[:, None]
        w = torch.from_numpy((batch['w'] / batch['w'].mean()).astype(np.float32)).to(dev)
        generator = torch.Generator().manual_seed(cfg.seed + len(self.history))
        n = len(x)
        for k in range(iterations):
            started = time.time()
            q = self.q_values(x)
            future = torch.stack([self.q_values(xn).max(dim=1).values for xn in nexts], dim=1)
            target = r + cfg.gamma * alive * future
            residual = float((w[:, None] * (target - q).abs()).sum() / w.sum() / 2)
            for _ in range(cfg.epochs_per_iteration):
                order = torch.randperm(n, generator=generator).to(dev)
                for first in range(0, n, cfg.minibatch):
                    i = order[first:first + cfg.minibatch]
                    loss = (w[i, None] * (self.preferences(x[i]) - target[i]).pow(2)).mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()
            self.history.append({'stage': label, 'iteration': k + 1, 'bellman_residual': residual,
                                 'mean_q': float((w[:, None] * q).sum() / w.sum() / 2),
                                 'seconds': time.time() - started})
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == iterations:
                print(f'  {label} iteration {k + 1}/{iterations}: weighted |Bellman residual| {residual:.4f} '
                      f'({time.time() - started:.1f} s)', flush=True)
