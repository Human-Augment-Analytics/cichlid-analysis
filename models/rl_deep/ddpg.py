"""Deep Deterministic Policy Gradient (Lillicrap et al., 2016) on the replay environment.

DDPG needs a continuous action, and the circling label is binary. The actor therefore outputs
``a`` in [-1, 1], and in training the label is circling with probability ``sigmoid(sharpness * a)``.
The expected reward is then smooth in ``a``, so the critic ``Q(s, a)`` has a useful gradient in
``a`` (a hard threshold gives a step function with zero gradient). A sharp link matters: with
the linear link ``(a + 1) / 2``, ``a = -0.5`` still labels a quarter of the steps as circling, the
labels flip at almost every step, the switch cost dominates, and the agent never sees a span.
Exploration adds Ornstein-Uhlenbeck noise (temporally correlated, as in the DDPG paper) to ``a``,
so exploratory labels come in runs. At prediction the label is circling when ``a > threshold``
(default 0).

The actor loss adds ``action_reg * mean(pre_tanh ** 2)``. Without it, the actor output can
saturate at +1 (circling everywhere): there the tanh is flat, the critic gradient cannot move it,
and every open span costs the switch and mismatch penalties to close, so the agent stays stuck.

DDPG is off-policy. The replay buffer stores only indices (video, step, mode, action, reward),
and the network inputs are rebuilt from the cached step observations at sampling time, so a
buffer of a million transitions needs about 30 MB.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np

from models.rl_deep.base import DeepAgent, device
from models.rl_deep.env import EXTRA_INPUTS, ReplayEnv


@dataclass
class DDPGConfig:
    gamma: float = 0.95
    total_steps: int = 1_000_000
    n_envs: int = 64
    warmup_steps: int = 20_000
    buffer: int = 1_000_000
    batch: int = 1024
    updates_per_step: int = 1
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    tau: float = 0.005
    noise: float = 0.15
    noise_theta: float = 0.15
    sharpness: float = 4.0
    action_reg: float = 0.1
    network: str = 'mlp'  # or 'transformer' (models/rl_deep/networks.py)
    critic_network: str = ''  # empty: the same as ``network``
    threshold: float = 0.0  # prediction labels circling when a > threshold
    hidden: int = 256  # MLP hidden width
    token_width: int = 128  # transformer token width
    heads: int = 4
    blocks: int = 2
    episode_steps: int = 512
    near_steps: int = 120
    near_start_prob: float = 0.5
    # Augmentation: standard deviation (frames) of the random move of each annotated span start and
    # end, at most mdp.JITTER_LIMIT (60) frames, in jitter_variants copies of each video's annotation;
    # each episode uses one (see env.py).
    jitter_frames: int = 0
    jitter_variants: int = 16
    window_steps: int = 4
    seed: int = 42


class Replay:
    FIELDS = {'vid': np.int16, 't': np.int64, 'mode': np.int8, 'a': np.float32, 'reward': np.float32,
              'terminal': np.bool_, 'next_t': np.int64, 'next_mode': np.int8}

    def __init__(self, capacity):
        self.capacity, self.size, self.cursor = capacity, 0, 0
        self.data = {k: np.zeros(capacity, dtype=d) for k, d in self.FIELDS.items()}

    def add(self, items):
        n = len(items['t'])
        index = (self.cursor + np.arange(n)) % self.capacity
        for key in self.FIELDS:
            self.data[key][index] = items[key]
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n, rng):
        index = rng.integers(self.size, size=n)
        return {k: v[index] for k, v in self.data.items()}


class DDPGAgent(DeepAgent):
    config_class = DDPGConfig
    algorithm = 'ddpg'

    def networks(self):
        return {'actor': self.network(1), 'critic': self.network(1, EXTRA_INPUTS + 1, self.config.critic_network or None)}

    def action(self, x):
        import torch

        return torch.tanh(self.nets['actor'](x)).squeeze(-1)

    def preferences(self, x):
        import torch

        a = self.action(x) - self.config.threshold
        return torch.stack([torch.zeros_like(a), a], dim=-1)

    def fit(self, videos):
        import torch

        cfg, dev = self.config, device()
        obs = self.prepare(videos)
        rng = np.random.default_rng(cfg.seed)
        env = ReplayEnv(videos, obs, self.reward, cfg.window_steps, cfg.n_envs, cfg.episode_steps,
                        cfg.near_steps, cfg.near_start_prob, rng, cfg.jitter_frames, cfg.jitter_variants, cfg.seed + 1)
        actor, critic = self.nets['actor'], self.nets['critic']
        actor_target, critic_target = copy.deepcopy(actor), copy.deepcopy(critic)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
        replay = Replay(cfg.buffer)
        vector_steps = max(1, cfg.total_steps // cfg.n_envs)
        print(f'DDPG: {vector_steps} steps of {cfg.n_envs} episodes ({vector_steps * cfg.n_envs:,} environment '
              f'steps), {cfg.updates_per_step} update(s) of {cfg.batch} per step', flush=True)

        def tensors(batch, prefix=''):
            return torch.from_numpy(env.inputs(batch['vid'], batch[prefix + 't'], batch[prefix + 'mode'])).to(dev)

        started, log = time.time(), {'critic_loss': [], 'q': [], 'reward': [], 'circling': []}
        noise = np.zeros(cfg.n_envs)
        for step in range(vector_steps):
            x = env.inputs()
            noise += -cfg.noise_theta * noise + cfg.noise * rng.normal(size=cfg.n_envs)
            if replay.size < cfg.warmup_steps:
                a = np.clip(noise * 3, -1, 1).astype(np.float32)  # wider correlated noise, no policy yet
            else:
                with torch.no_grad():
                    a = self.action(torch.from_numpy(x).to(dev)).cpu().numpy()
                a = np.clip(a + noise, -1, 1).astype(np.float32)
            label = (rng.random(cfg.n_envs) < 1 / (1 + np.exp(-cfg.sharpness * a))).astype(np.int8)
            out = env.step(label)
            replay.add({**out, 'a': a})
            log['reward'].append(out['reward'].mean())
            log['circling'].append(label.mean())
            if replay.size < cfg.warmup_steps:
                continue
            for _ in range(cfg.updates_per_step):
                batch = replay.sample(cfg.batch, rng)
                xb, xn = tensors(batch), tensors(batch, 'next_')
                ab = torch.from_numpy(batch['a']).to(dev).unsqueeze(-1)
                rb = torch.from_numpy(batch['reward']).to(dev)
                alive = torch.from_numpy(1.0 - batch['terminal'].astype(np.float32)).to(dev)
                with torch.no_grad():
                    an = torch.tanh(actor_target(xn))
                    target = rb + cfg.gamma * alive * critic_target(torch.cat([xn, an], -1)).squeeze(-1)
                q = critic(torch.cat([xb, ab], -1)).squeeze(-1)
                critic_loss = (q - target).pow(2).mean()
                critic_opt.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                critic_opt.step()
                pre = actor(xb)
                actor_loss = -critic(torch.cat([xb, torch.tanh(pre)], -1)).mean() + cfg.action_reg * pre.pow(2).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()
                with torch.no_grad():
                    for net, target_net in ((actor, actor_target), (critic, critic_target)):
                        for p, tp in zip(net.parameters(), target_net.parameters()):
                            tp.mul_(1 - cfg.tau).add_(cfg.tau * p)
                log['critic_loss'].append(float(critic_loss.detach()))
                log['q'].append(float(q.mean().detach()))
            if (step + 1) % 1000 == 0 or step + 1 == vector_steps:
                row = {'environment_steps': (step + 1) * cfg.n_envs, 'mean_reward': float(np.mean(log['reward'])),
                       'circling_actions': float(np.mean(log['circling'])),
                       'critic_loss': float(np.mean(log['critic_loss'])) if log['critic_loss'] else None,
                       'mean_q': float(np.mean(log['q'])) if log['q'] else None,
                       'seconds': time.time() - started}
                self.history.append(row)
                print(f'  {row["environment_steps"]:,} steps: reward/step {row["mean_reward"]:+.3f}, circling '
                      f'{row["circling_actions"]:.2f}, critic loss {row["critic_loss"] or 0:.3f}, '
                      f'Q {row["mean_q"] or 0:+.2f}', flush=True)
                started, log = time.time(), {k: [] for k in log}
        for net in self.nets.values():
            net.eval()
        return self
