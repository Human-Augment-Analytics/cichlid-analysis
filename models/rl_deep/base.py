"""Networks, prediction and persistence shared by the PPO and DDPG agents."""
from __future__ import annotations

import dataclasses
import io
import os

import numpy as np

from models.rl_deep.env import EXTRA_INPUTS, normalization, normalized, table_inputs
from models.rl_fqi.fqi import table_spans
from models.rl_fqi.mdp import STEP, Reward


def device():
    """CUDA if present, else the CPU. ``RL_DEVICE`` (for example ``mps``) overrides the choice."""
    import torch

    return torch.device(os.environ.get('RL_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))


class DeepAgent:
    """Subclasses define ``config_class``, ``networks()``, ``preferences(x)`` and ``fit(videos)``."""

    config_class = None
    algorithm = None

    def __init__(self, config=None, reward=None, columns=None):
        self.config = config or self.config_class()
        self.reward = reward or Reward()
        self.columns = list(columns or [])
        self.history = []
        self.mean = self.std = None
        self.nets = None

    def network(self, outputs, extra=EXTRA_INPUTS, kind=None):
        """A network for this agent's input (the window and ``extra`` more values) on the device."""
        from models.rl_deep.networks import build

        return build(self.config, len(self.columns), extra, outputs, kind).to(device())

    def prepare(self, videos):
        import torch

        torch.manual_seed(self.config.seed)
        self.mean, self.std = normalization(videos)
        self.nets = self.networks()
        return [normalized(v.obs, self.mean, self.std) for v in videos]

    def preference_table(self, obs, chunk=8192):
        """``P[t, mode, action]``: the policy's preference for each action in both modes."""
        return self.normalized_table(normalized(obs, self.mean, self.std), chunk)

    def normalized_table(self, obs, chunk=8192):
        """``preference_table`` of already standardized step observations."""
        import torch

        out = np.empty((len(obs), 2, 2), dtype=np.float32)
        dev = device()
        with torch.no_grad():
            for first in range(0, len(obs), chunk):
                last = min(first + chunk, len(obs))
                x = torch.from_numpy(table_inputs(obs, first, last, self.config.window_steps)).to(dev)
                out[first:last] = self.preferences(x).cpu().numpy().reshape(last - first, 2, 2)
        return out

    def predict_spans(self, obs, frame_count):
        return table_spans(self.preference_table(obs), frame_count)

    def state(self):
        import torch

        nets = {}
        for key, net in self.nets.items():
            buffer = io.BytesIO()
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, buffer)
            nets[key] = buffer.getvalue()
        return {'config': dataclasses.asdict(self.config), 'reward': self.reward.as_dict(),
                'columns': self.columns, 'step': STEP, 'history': self.history,
                'mean': self.mean, 'std': self.std, 'nets': nets}

    @classmethod
    def from_state(cls, state):
        import torch

        if state['step'] != STEP:
            raise ValueError(f'model uses {state["step"]}-frame steps, this code {STEP}')
        agent = cls(cls.config_class(**state['config']), Reward(**state['reward']), state['columns'])
        agent.history, agent.mean, agent.std = state['history'], state['mean'], state['std']
        agent.nets = agent.networks()
        for key, raw in state['nets'].items():
            agent.nets[key].load_state_dict(torch.load(io.BytesIO(raw), map_location=device()))
            agent.nets[key].eval()
        return agent
