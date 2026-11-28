"""Replay environment, state encoding and learning tests for the PPO and DDPG agents."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from evaluation.metrics import evaluate_video
from models.rl_deep.ddpg import DDPGAgent, DDPGConfig, Replay
from models.rl_deep.env import EXTRA_INPUTS, ReplayEnv, encode, normalization, normalized, table_inputs
from models.rl_deep.ppo import PPOAgent, PPOConfig
from models.rl_fqi.fqi import Video
from models.rl_fqi.mdp import STEP, Reward, rewards, step_labels


def synthetic_videos(count=2, steps=3000, seed=3):
    rng = np.random.default_rng(seed)
    videos = []
    for index in range(count):
        spans = []
        for start in rng.choice(np.arange(50, steps - 100, 120), 12, replace=False):
            length = int(rng.integers(20, 60))
            spans.append((int(start) * STEP, (int(start) + length) * STEP - 1))
        labels = step_labels(spans, steps * STEP)
        signal = labels + rng.normal(0, 0.6, steps)
        for burst in rng.choice(steps - 3, 40, replace=False):
            signal[burst:burst + int(rng.integers(1, 4))] += 1.0
        obs = np.column_stack([signal, np.convolve(signal, np.ones(5) / 5, 'same'), rng.normal(size=steps)])
        videos.append(Video.from_spans(f'v{index}', obs, steps * STEP, spans))
    return videos


def held_out_scores(agent, video):
    spans, _ = agent.predict_spans(video.obs, video.frame_count)
    return evaluate_video([tuple(s) for s in video.spans.tolist()], [(s, e) for s, e, _ in spans], video.frame_count)


class EnvironmentTests(unittest.TestCase):
    def test_encoding_matches_the_prediction_table_layout(self):
        obs = np.arange(12, dtype=np.float32).reshape(6, 2)
        x = encode(obs[:2], np.array([0, 1]))
        self.assertEqual(EXTRA_INPUTS, 1)
        np.testing.assert_array_equal(x, [[0, 1, 0], [2, 3, 1]])
        table = table_inputs(obs, 1, 3, window_steps=2)
        # Rows (t, mode): step 1 in mode 0 and 1, then step 2 in mode 0 and 1.
        np.testing.assert_array_equal(table, [[2, 3, 4, 5, 0], [2, 3, 4, 5, 1], [4, 5, 6, 7, 0], [4, 5, 6, 7, 1]])

    def test_normalization_ignores_missing_values(self):
        video = Video.from_spans('v', np.array([[1.0, np.nan], [3.0, 2.0]]), 2 * STEP, [])
        mean, std = normalization([video])
        np.testing.assert_allclose(mean, [2, 2])
        np.testing.assert_allclose(normalized(video.obs, mean, std), [[-1, 0], [1, 0]])

    def test_environment_steps_use_the_shared_rewards_and_reset(self):
        video = synthetic_videos(1)[0]
        reward = Reward()
        env = ReplayEnv([video], [video.obs], reward, 4, 8, episode_steps=3, near_steps=10, near_start_prob=1.0,
                        rng=np.random.default_rng(0))
        near = env.near[0]
        self.assertTrue(np.all(np.isin(env.t, near)))
        for step in range(3):
            before = env.t.copy()
            action = np.ones(8, dtype=np.int8)
            out = env.step(action)
            expected = rewards(out['t'], out['mode'], out['duration'], action, video.labels, video.spans,
                               video.frame_count, reward)
            np.testing.assert_allclose(out['reward'], expected)
            np.testing.assert_array_equal(out['t'], before)
        self.assertTrue(out['truncated'].all())
        np.testing.assert_array_equal(env.mode, 0)
        np.testing.assert_array_equal(env.left, 3)

    def test_replay_buffer_wraps(self):
        replay = Replay(5)
        for start in (0, 3):
            items = {k: np.arange(start, start + 3).astype(d) for k, d in Replay.FIELDS.items()}
            replay.add(items)
        self.assertEqual(replay.size, 5)
        np.testing.assert_array_equal(replay.data['t'], [5, 1, 2, 3, 4])


def check_learning(name, network='mlp'):
    """Fit one agent on a synthetic video and check it on another; raises on failure."""
    videos = synthetic_videos()
    reward, columns = Reward(), ['signal', 'smooth', 'noise']
    size = {'network': network, 'hidden': 64, 'token_width': 32, 'heads': 2, 'blocks': 1}
    if name == 'ppo':
        agent = PPOAgent(PPOConfig(total_steps=200_000, n_envs=64, rollout_steps=64, minibatch=1024,
                                   near_steps=80, episode_steps=256, **size), reward, columns)
    else:
        # Without the duration in its input, DDPG needs about 300k steps here (at 150k its spans still stay open).
        agent = DDPGAgent(DDPGConfig(total_steps=300_000, n_envs=32, warmup_steps=5000, batch=256,
                                     near_steps=80, episode_steps=256, **size), reward, columns)
    agent.fit(videos[:1])
    result = held_out_scores(agent, videos[1])
    assert result['frame_f1'] > (0.85 if name == 'ppo' else 0.75), result
    assert result['f1@50'] > 0.6, result
    restored = type(agent).from_state(agent.state())
    np.testing.assert_allclose(restored.preference_table(videos[1].obs[:50]),
                               agent.preference_table(videos[1].obs[:50]), atol=1e-5)
    print(f'{name} {network}: frame-F1 {result["frame_f1"]:.3f}, F1@50 {result["f1@50"]:.3f}')


class LearnerTests(unittest.TestCase):
    """Each agent trains in a child process: on macOS, PyTorch and XGBoost (used by the FQI tests)
    load different OpenMP runtimes, and XGBoost then crashes in the same process. The training
    pipelines never load both, because every model runs in its own subprocess."""

    def test_agents_learn_sustained_spans(self):
        root = Path(__file__).resolve().parents[1]
        # The transformer is checked with PPO only: DDPG with it takes about 2 minutes here.
        for name, network in (('ppo', 'mlp'), ('ddpg', 'mlp'), ('ppo', 'transformer')):
            with self.subTest(name=name, network=network):
                result = subprocess.run(
                    [sys.executable, '-c',
                     f'from tests.test_rl_deep import check_learning; check_learning({name!r}, {network!r})'],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(root)}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])


if __name__ == '__main__':
    unittest.main()
