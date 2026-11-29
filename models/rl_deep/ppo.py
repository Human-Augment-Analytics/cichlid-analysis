"""Proximal Policy Optimization (Schulman et al., 2017) on the replay environment.

A policy network gives the probabilities of the two actions; a value network estimates the
discounted return. Each update collects ``rollout_steps`` steps from ``n_envs`` parallel
episodes with the current policy, computes generalized advantage estimates (GAE), and makes
``epochs`` passes of clipped-ratio policy gradient on minibatches. PPO is on-policy: it learns
only from steps that the current policy collected, so it needs many more environment steps
than the FQI agent, which reuses every annotated step for all actions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from models.rl_deep.base import DeepAgent, device
from models.rl_deep.env import EXTRA_INPUTS, ReplayEnv


@dataclass
class PPOConfig:
    gamma: float = 0.95
    gae_lambda: float = 0.95
    total_steps: int = 4_000_000
    n_envs: int = 128
    rollout_steps: int = 128
    epochs: int = 4
    minibatch: int = 4096
    learning_rate: float = 3e-4
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    network: str = 'mlp'  # or 'transformer' (models/rl_deep/networks.py)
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


class PPOAgent(DeepAgent):
    config_class = PPOConfig
    algorithm = 'ppo'

    def networks(self):
        return {'policy': self.network(2), 'value': self.network(1)}

    def preferences(self, x):
        return self.nets['policy'](x)

    def fit(self, videos):
        import torch
        from torch.distributions import Categorical

        cfg, dev = self.config, device()
        obs = self.prepare(videos)
        rng = np.random.default_rng(cfg.seed)
        env = ReplayEnv(videos, obs, self.reward, cfg.window_steps, cfg.n_envs, cfg.episode_steps,
                        cfg.near_steps, cfg.near_start_prob, rng, cfg.jitter_frames, cfg.jitter_variants, cfg.seed + 1)
        policy, value = self.nets['policy'], self.nets['value']
        params = [*policy.parameters(), *value.parameters()]
        optimizer = torch.optim.Adam(params, lr=cfg.learning_rate)
        steps, n = cfg.rollout_steps, cfg.n_envs
        updates = max(1, cfg.total_steps // (steps * n))
        width = len(self.columns) * cfg.window_steps + EXTRA_INPUTS
        print(f'PPO: {updates} updates of {steps} x {n} steps ({updates * steps * n:,} environment steps)',
              flush=True)

        def values(x):
            return value(torch.from_numpy(x).to(dev)).squeeze(-1).cpu().numpy()

        x = env.inputs()
        for update in range(updates):
            started = time.time()
            for group in optimizer.param_groups:
                group['lr'] = cfg.learning_rate * (1 - update / updates)
            xs = np.empty((steps, n, width), dtype=np.float32)
            actions = np.empty((steps, n), dtype=np.int64)
            logps, vals, rews, dones = (np.empty((steps, n), dtype=np.float32) for _ in range(4))
            with torch.no_grad():
                for s in range(steps):
                    xt = torch.from_numpy(x).to(dev)
                    dist = Categorical(logits=policy(xt))
                    a = dist.sample()
                    xs[s], actions[s] = x, a.cpu().numpy()
                    logps[s] = dist.log_prob(a).cpu().numpy()
                    vals[s] = value(xt).squeeze(-1).cpu().numpy()
                    out = env.step(actions[s])
                    r, truncated = out['reward'].copy(), out['truncated']
                    if truncated.any():  # bootstrap from the state the episode was cut at
                        r[truncated] += cfg.gamma * values(env.inputs(
                            out['vid'][truncated], out['next_t'][truncated], out['next_mode'][truncated]))
                    rews[s], dones[s] = r, out['terminal'] | truncated
                    x = env.inputs()
                last = values(x)
            advantages = np.zeros_like(rews)
            running = np.zeros(n, dtype=np.float32)
            for s in reversed(range(steps)):
                following = last if s == steps - 1 else vals[s + 1]
                alive = 1.0 - dones[s]
                delta = rews[s] + cfg.gamma * following * alive - vals[s]
                running = delta + cfg.gamma * cfg.gae_lambda * alive * running
                advantages[s] = running
            returns = advantages + vals
            flat = lambda a: torch.from_numpy(a.reshape(steps * n, *a.shape[2:])).to(dev)  # noqa: E731
            bx, ba, blogp, badv, bret = flat(xs), flat(actions), flat(logps), flat(advantages), flat(returns)
            badv = (badv - badv.mean()) / (badv.std() + 1e-8)
            kls, entropies, value_losses = [], [], []
            for _ in range(cfg.epochs):
                order = torch.randperm(steps * n, device=dev)
                for first in range(0, steps * n, cfg.minibatch):
                    idx = order[first:first + cfg.minibatch]
                    dist = Categorical(logits=policy(bx[idx]))
                    logp = dist.log_prob(ba[idx])
                    ratio = torch.exp(logp - blogp[idx])
                    clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                    policy_loss = -torch.min(ratio * badv[idx], clipped * badv[idx]).mean()
                    value_loss = 0.5 * (value(bx[idx]).squeeze(-1) - bret[idx]).pow(2).mean()
                    entropy = dist.entropy().mean()
                    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()
                    kls.append(float((blogp[idx] - logp).mean().detach()))
                    entropies.append(float(entropy.detach()))
                    value_losses.append(float(value_loss.detach()))
            row = {'update': update + 1, 'environment_steps': (update + 1) * steps * n,
                   'mean_reward': float(rews.mean()), 'circling_actions': float(actions.mean()),
                   'entropy': float(np.mean(entropies)), 'approx_kl': float(np.mean(kls)),
                   'value_loss': float(np.mean(value_losses)), 'seconds': time.time() - started}
            self.history.append(row)
            if update == 0 or (update + 1) % 20 == 0 or update + 1 == updates:
                print(f'  update {update + 1}/{updates}: reward/step {row["mean_reward"]:+.3f}, circling '
                      f'{row["circling_actions"]:.2f}, entropy {row["entropy"]:.3f}, KL {row["approx_kl"]:.4f}',
                      flush=True)
        for net in self.nets.values():
            net.eval()
        return self
