"""Network bodies for the PPO and DDPG agents: an MLP, or a transformer over the look-ahead window.

Both take the same flat input: the standardized look-ahead window (``window_steps`` steps of
``features`` values, step after step), then the extra inputs (the mode; for the DDPG critic also
the action). Thus the environment, the replay buffer and the prediction table do not depend on
the network.

Terms
-----
token
    One vector of ``token_width`` values that the transformer attends over. There is one token
    for each step of the look-ahead window (a linear projection of its features) and one summary
    token (a linear projection of the extra inputs).
transformer block
    Pre-LayerNorm multi-head self-attention over the tokens, then a two-layer feed-forward
    network (GELU, width ``2 * token_width``), each with a residual connection (Vaswani et al.,
    2017). There is no dropout: the learners already have noisy targets.

The output head reads only the summary token after the last block. So the mode (and action)
decides which parts of the window the head attends to.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(inputs, outputs, hidden, layers=2):
    parts, width = [], inputs
    for _ in range(layers):
        parts += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.Tanh()]
        width = hidden
    parts.append(nn.Linear(width, outputs))
    return nn.Sequential(*parts)


class WindowTransformer(nn.Module):
    def __init__(self, features, window_steps, extra, outputs, width=128, heads=4, blocks=2):
        super().__init__()
        self.features, self.window_steps = features, window_steps
        self.step_in = nn.Linear(features, width)
        # Without extra inputs the summary token is a learned vector (a class token).
        self.extra_in = nn.Linear(extra, width) if extra else None
        self.summary = None if extra else nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(window_steps + 1, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, x):
        split = self.features * self.window_steps
        steps = self.step_in(x[:, :split].reshape(len(x), self.window_steps, self.features))
        summary = (self.extra_in(x[:, split:]).unsqueeze(1) if self.extra_in is not None
                   else self.summary.expand(len(x), 1, -1))
        tokens = torch.cat([summary, steps], dim=1) + self.position
        return self.head(self.blocks(tokens)[:, 0])


def build(config, features, extra, outputs, kind=None):
    """The network that ``kind`` (default ``config.network``) names: 'mlp' or 'transformer'."""
    kind = kind or config.network
    if kind == 'mlp':
        return mlp(features * config.window_steps + extra, outputs, config.hidden)
    if kind == 'transformer':
        return WindowTransformer(features, config.window_steps, extra, outputs, config.token_width,
                                 config.heads, config.blocks)
    raise ValueError(f'unknown network {kind!r} (mlp or transformer)')
