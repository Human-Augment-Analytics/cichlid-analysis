"""Replay environment, state encoding and learning tests for the PPO, DDPG, Neural FQI and Decision Transformer agents."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from textwrap import dedent

import numpy as np

from evaluation.metrics import evaluate_video
from models.rl_deep.ddpg import DDPGAgent, DDPGConfig, Replay
from models.rl_deep.dt import (DecisionTransformerAgent, DTConfig, bout_length_weights, context_start_cdf,
                               corrupted_actions, discounted_returns, short_pause_mask, trajectory_returns,
                               trajectory_states)
from models.rl_deep.nfqi import NeuralFQI, NFQIConfig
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

    def test_jittered_environment_rewards_each_episode_from_its_label_variant(self):
        video = synthetic_videos(1)[0]
        reward = Reward()
        plain = ReplayEnv([video], [video.obs], reward, 4, 16, 50, 10, 1.0, np.random.default_rng(0))
        env = ReplayEnv([video], [video.obs], reward, 4, 16, 50, 10, 1.0, np.random.default_rng(0),
                        jitter_frames=30, jitter_variants=4, jitter_seed=1)
        np.testing.assert_array_equal(env.t, plain.t)  # the same episodes as without jitter
        self.assertEqual(len(env.variants[0]), 4)
        self.assertFalse(all(np.array_equal(v.spans, video.spans) for v in env.variants[0]))
        for _ in range(60):
            action = np.random.default_rng(len(env.t)).integers(0, 2, 16).astype(np.int8)
            variant = env.variant.copy()
            out = env.step(action)
            for i in range(16):
                labelled = env.variants[0][variant[i]]
                expected = rewards(out['t'][i:i + 1], out['mode'][i:i + 1], out['duration'][i:i + 1],
                                   action[i:i + 1], labelled.labels, labelled.spans, video.frame_count, reward)
                np.testing.assert_allclose(out['reward'][i:i + 1], expected)

    def test_replay_buffer_wraps(self):
        replay = Replay(5)
        for start in (0, 3):
            items = {k: np.arange(start, start + 3).astype(d) for k, d in Replay.FIELDS.items()}
            replay.add(items)
        self.assertEqual(replay.size, 5)
        np.testing.assert_array_equal(replay.data['t'], [5, 1, 2, 3, 4])


class DecisionTransformerDataTests(unittest.TestCase):
    def test_bout_length_weights_balance_events_and_preserve_total_circling_weight(self):
        short = np.array([0, 0.5, 1, 1, 1, 0.25, 1])
        long = np.r_[np.ones(8), 0]
        background = np.zeros(3)
        short_weights, long_weights, background_weights = bout_length_weights([short, long, background], power=1)

        self.assertAlmostEqual(float(short_weights[1:5].sum()), float(long_weights[:8].sum()), places=6)
        total_circling_weight = short_weights[1:5].sum() + long_weights[:8].sum() + short_weights[-1]
        self.assertAlmostEqual(float(total_circling_weight), 13.0, places=5)
        self.assertEqual(short_weights[-1], short_weights[1])
        np.testing.assert_array_equal(short_weights[[0, 5]], 1)
        np.testing.assert_array_equal(long_weights[-1:], 1)
        np.testing.assert_array_equal(background_weights, 1)
        np.testing.assert_array_equal(bout_length_weights([background], power=1)[0], 1)

    def test_training_context_sampling_downweights_only_low_track_background(self):
        tracks = np.array([0, 1.49, 1.49, 1.5, np.nan, 0, 1])
        obs = np.column_stack([np.zeros(len(tracks)), tracks])
        video = Video.from_spans('v', obs, len(obs) * STEP, [(2 * STEP, 2 * STEP + 2)],
                                 negatives=[(5 * STEP, 6 * STEP - 1)])
        cdf = context_start_cdf(video, context=3, track_index=1, low_track_weight=0.25)
        np.testing.assert_allclose(np.diff(cdf, prepend=0), [0.5, 0.75, 1, 1, 0.75])
        np.testing.assert_allclose(context_start_cdf(video, 3, 1, 1), np.arange(1, 6))

    def test_short_pause_mask_marks_only_brief_annotated_gaps_between_bouts(self):
        labels = np.array([0, 1, 0.25, 0.5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0])
        expected = np.zeros(len(labels), dtype=bool)
        expected[[2, 4, 5, 6, 7]] = True
        np.testing.assert_array_equal(short_pause_mask(labels), expected)
        np.testing.assert_array_equal(short_pause_mask(np.zeros(5)), np.zeros(5, dtype=bool))

    def test_action_loss_weights_selected_targets(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import numpy as np
            import torch

            from models.rl_deep.dt import DTConfig, action_loss, bout_start_mask, short_pause_mask

            labels = np.array([0.5, 1, 0.25, 1, 0, 1, 0, 1])
            starts = bout_start_mask(labels)
            np.testing.assert_array_equal(np.flatnonzero(starts), [0, 3, 5, 7])
            assert not bout_start_mask(np.zeros(3)).any()
            starts = torch.from_numpy(starts)[None, :]
            pauses = torch.from_numpy(short_pause_mask(labels))[None, :]

            previous = torch.tensor([[0, 1, 1, 0, 0, 1, 0, 0]])
            target = torch.tensor([[1, 1, 0, 0, 1, 1, 0, 1]])
            logits = torch.stack([torch.zeros(8), torch.linspace(-2, 2, 8)], dim=-1)[None, :]
            step_loss = torch.nn.functional.cross_entropy(logits[0], target[0], reduction='none')
            start_weights = torch.tensor([4, 1, 1, 1, 1, 1, 1, 4])
            combined_weights = torch.tensor([4, 1, 5, 1, 1, 1, 5, 4])
            config = DTConfig(bout_start_loss_weight=4, pause_loss_weight=5)
            torch.testing.assert_close(action_loss(logits, target, previous, config), step_loss.mean())
            torch.testing.assert_close(action_loss(logits, target, previous, config, bout_starts=starts),
                                       (step_loss * start_weights).sum() / start_weights.sum())
            torch.testing.assert_close(action_loss(logits, target, previous, config, pauses, starts),
                                       (step_loss * combined_weights).sum() / combined_weights.sum())

            # An annotated bout's weight applies only where the sampled trajectory labels it circling.
            bout_weights = torch.tensor([[2, 2, 1, 0.5, 1, 0.5, 1, 0.5]])
            active_weights = torch.tensor([2, 2, 1, 1, 1, 0.5, 1, 0.5])
            torch.testing.assert_close(action_loss(logits, target, previous, config, bout_weights=bout_weights),
                                       (step_loss * active_weights).sum() / active_weights.sum())

            # open_loss_weight: circling targets whose previous label is background (steps 0, 4 and 7 here).
            open_weights = torch.tensor([3, 1, 1, 1, 3, 1, 1, 3])
            torch.testing.assert_close(action_loss(logits, target, previous, DTConfig(open_loss_weight=3)),
                                       (step_loss * open_weights).sum() / open_weights.sum())
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_noise_free_behaviour_is_the_expert_and_noise_adds_errors(self):
        video = synthetic_videos(1)[0]
        expert = (video.labels >= 0.5).astype(np.int8)
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(corrupted_actions(expert, 0.0, rng), expert)
        noisy = corrupted_actions(expert, 0.5, rng)
        self.assertGreater((noisy != expert).sum(), 0)
        reviewed = np.zeros(len(expert), dtype=bool)
        reviewed[100:110] = True
        hits = [corrupted_actions(np.zeros_like(expert), 1.0, np.random.default_rng(s), reviewed)[100:110].any()
                for s in range(40)]
        self.assertGreater(np.mean(hits), 0.1)  # false spans go into reviewed hard negatives

    def test_returns_and_states_follow_the_shared_rewards(self):
        r = np.array([1.0, -2.0, 0.5, 3.0])
        g = discounted_returns(r, 0.9)
        np.testing.assert_allclose(g, [1 + 0.9 * (-2 + 0.9 * (0.5 + 0.9 * 3)), -2 + 0.9 * (0.5 + 0.9 * 3),
                                       0.5 + 0.9 * 3, 3.0])
        actions = np.array([0, 1, 1, 0, 0, 1], dtype=np.int8)
        modes, durations = trajectory_states(actions)
        np.testing.assert_array_equal(modes, [0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(durations, [1, 2, 1, 2, 1, 2])
        video = synthetic_videos(1)[0]
        expert = (video.labels >= 0.5).astype(np.int8)
        reward = Reward()
        modes, durations = trajectory_states(expert)
        r = rewards(np.arange(len(expert)), modes, durations, expert, video.labels, video.spans, video.frame_count,
                    reward)
        np.testing.assert_allclose(trajectory_returns(video, expert, reward, 0.95)[-1], r[-1])

    def test_expert_variant_has_zero_return_token(self):
        videos = synthetic_videos(1)
        agent = DecisionTransformerAgent(DTConfig(variants=4, jitter_frames=15), Reward(), ['a', 'b', 'c'])
        (actions, previous, returns), = agent.trajectories(videos, np.random.default_rng(0))
        np.testing.assert_array_equal(returns[0], 0)
        # The rounded annotation is not always optimal (dropping a 2-step span saves its switch costs), but errors
        # cost return on average.
        self.assertLess(returns[1:].mean(), 0)
        self.assertLess(returns[-1].min(), -1)
        np.testing.assert_array_equal(previous[:, 1:], actions[:, :-1])

    def test_recovery_variants_train_expert_targets_with_noisy_history(self):
        videos = synthetic_videos(1)
        columns = ['a', 'b', 'c']
        agent = DecisionTransformerAgent(DTConfig(variants=5, jitter_frames=15), Reward(), columns)
        (behaviour, behaviour_history, behaviour_returns), = agent.trajectories(videos, np.random.default_rng(0))
        agent.config.recovery_variants = 2
        (targets, history, returns), = agent.trajectories(videos, np.random.default_rng(0))

        recovery, regular = [1, 3], [0, 2, 4]
        np.testing.assert_array_equal(history, behaviour_history)
        np.testing.assert_array_equal(targets[regular], behaviour[regular])
        np.testing.assert_array_equal(returns[regular], behaviour_returns[regular])
        np.testing.assert_array_equal(returns[recovery], 0)
        self.assertTrue(np.any(history[recovery, 1:] != targets[recovery, :-1]))

        agent.config.max_noise = 0
        (expert, _, _), = agent.trajectories(videos, np.random.default_rng(0))
        np.testing.assert_array_equal(targets[recovery], expert[recovery])

    def test_recovery_miss_prob_leaves_bouts_out_of_the_recovery_history_only(self):
        videos = synthetic_videos(1)
        config = DTConfig(variants=5, max_noise=0, recovery_variants=2, recovery_miss_prob=1.0)
        agent = DecisionTransformerAgent(config, Reward(), ['a', 'b', 'c'])
        (targets, history, returns), = agent.trajectories(videos, np.random.default_rng(0))
        expert = (videos[0].labels >= 0.5).astype(np.int8)
        recovery, regular = [1, 3], [0, 2, 4]
        np.testing.assert_array_equal(targets, np.broadcast_to(expert, targets.shape))  # noise 0: expert targets
        np.testing.assert_array_equal(history[recovery], 0)  # every bout missing from the recovery history
        np.testing.assert_array_equal(history[regular, 1:], targets[regular, :-1])
        np.testing.assert_array_equal(returns[recovery], 0)
        with self.assertRaises(ValueError):
            DecisionTransformerAgent(DTConfig(recovery_miss_prob=0.5), Reward(), ['a']).trajectories(
                videos, np.random.default_rng(0))

    def test_video_standardization_and_embedding_projection(self):
        from models.rl_deep.dt import video_centred
        rng = np.random.default_rng(0)
        obs = rng.normal(5, 3, (2000, 2)).astype(np.float32)
        obs[:10, 1] = np.nan
        std = np.array([3.0, 3.0], np.float32)
        z = video_centred(obs, std)
        self.assertLess(abs(np.median(z[:, 0])), 0.01)
        np.testing.assert_array_equal(z[:10, 1], 0)
        np.testing.assert_allclose(video_centred(obs + 7, std), z, atol=1e-4)  # a per-video offset cancels
        np.testing.assert_allclose(np.std(z[:, 0]), 1.0, atol=0.05)  # the training scale is kept
        columns = ['a', 'dino_000', 'dino_001', 'dino_002']
        raw = np.column_stack([rng.normal(size=500), rng.normal(size=(500, 3)) @ np.diag([3.0, 1.0, 0.1])])
        raw[:5, 1:] = np.nan
        agent = DecisionTransformerAgent(DTConfig(embedding_pcs=2), Reward(), columns)
        agent.fit_projection([raw])
        out = agent.projected(raw)
        self.assertEqual(out.shape, (500, 3))
        self.assertEqual(agent.input_width(), 3)
        self.assertTrue(np.isnan(out[:5, 1:]).all())
        np.testing.assert_allclose(np.std(out[5:, 1:], axis=0), 1.0, atol=0.05)  # whitened

    def test_action_history_dropout_masks_only_training_action_embeddings(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import torch

            from models.rl_deep.dt import DTConfig, network

            config = DTConfig(context_steps=4, window_steps=1, token_width=8, heads=2, blocks=1,
                              dropout=0, action_history_dropout=0.5)
            net = network(2, config)
            states = torch.ones(3, 4, 2)
            previous = torch.tensor([[0, 1, 1, 0]]).repeat(3, 1)
            returns = torch.full((3, 4), -0.25)
            inputs = []
            net.drop.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))

            torch.manual_seed(3)
            hidden = torch.rand(previous.shape) < 0.5
            assert hidden.any() and not hidden.all()
            torch.manual_seed(3)
            with torch.no_grad():
                net.train()
                net(states, previous, returns)
                net.eval()
                logits = net(states, previous, returns)
                action = net.action_in(previous)
                base = net.state_in(states) + net.position + net.return_in(returns.unsqueeze(-1))
                torch.testing.assert_close(inputs[0], base + action.masked_fill(hidden.unsqueeze(-1), 0))
                torch.testing.assert_close(inputs[1], base + action)

                config.action_history_dropout = 0
                torch.testing.assert_close(net(states, previous, returns), logits, rtol=0, atol=0)
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_blockwise_rollout_equals_step_by_step(self):
        """Run in a child process (PyTorch; see LearnerTests)."""
        root = Path(__file__).resolve().parents[1]
        code = ('import numpy as np\n'
                'from tests.test_rl_deep import synthetic_videos\n'
                'from models.rl_deep.dt import DecisionTransformerAgent, DTConfig\n'
                'from models.rl_fqi.mdp import Reward\n'
                'video = synthetic_videos(1, steps=1600)[0]\n'
                'agent = DecisionTransformerAgent(DTConfig(context_steps=16, token_width=32, heads=2, blocks=1),'
                ' Reward(), ["a", "b", "c"])\n'
                'agent.prepare([video])\n'
                'for bias in (0.0, 0.3):\n'
                '    agent.nets["dt"].head[1].bias.data[1] = bias  # a flickering and a mostly constant policy\n'
                '    a1, d1 = agent.rollout(video.obs, block=1)\n'
                '    a2, d2 = agent.rollout(video.obs, block=64)\n'
                '    assert (a1 == a2).all() and 0 < a1.sum() < len(a1), (a1.sum(), (a1 != a2).sum())\n'
                '    np.testing.assert_allclose(d1, d2, atol=1e-5)\n'
                'agent.config.input_normalization = "video"\n'
                'restored = DecisionTransformerAgent.from_state(agent.state())\n'
                'np.testing.assert_allclose(restored.rollout(video.obs, block=64)[1], agent.rollout(video.obs, block=64)[1],'
                ' atol=1e-5)\n')
        result = subprocess.run([sys.executable, '-c', code], cwd=root, env={**os.environ, 'PYTHONPATH': str(root)},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_bout_open_margin_changes_only_opening_and_respects_live_lookahead(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import numpy as np
            import torch

            from models.rl_deep.dt import DecisionTransformerAgent, DTConfig
            from models.rl_fqi.mdp import STEP

            class ReadLastObservation(torch.nn.Module):
                def forward(self, states, previous, returns):
                    score = states[..., -1]
                    return torch.stack([torch.zeros_like(score), score], dim=-1)

            agent = DecisionTransformerAgent(DTConfig(window_steps=8, context_steps=4), columns=['score'])
            agent.mean, agent.std = np.array([0.0]), np.array([1.0])
            agent.nets = {'dt': ReadLastObservation()}
            scores = [0.3, 0.6, 1.0, 0.4, 0.2, -0.2, 0.4, 1.1, 0.25, -0.1]
            obs = np.array([0.0] * 7 + scores, dtype=np.float32)[:, None]
            expected = [1, 1, 1, 1, 1, 0, 1, 1, 1, 0] + [0] * 7
            np.testing.assert_array_equal(agent.rollout(obs)[0], expected)

            agent.config.bout_open_margin = 0.7
            expected = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0] + [0] * 7
            np.testing.assert_array_equal(agent.rollout(obs, block=1)[0], expected)
            spans, rollout = agent.predict_spans(obs, len(obs) * STEP)
            np.testing.assert_array_equal(rollout['action'], expected)
            np.testing.assert_allclose(rollout['advantage'][:len(scores)], scores)
            assert [(start, end) for start, end, _ in spans] == [(2 * STEP, 5 * STEP - 1), (7 * STEP, 9 * STEP - 1)]
            for t in range(len(scores)):
                _, prefix = agent.predict_spans(obs[:t + 8], (t + 8) * STEP)
                np.testing.assert_array_equal(prefix['action'][:t + 1], rollout['action'][:t + 1])

            # Only consecutive weak positives open a bout. A strong score can still open immediately.
            agent.config.bout_open_on_two_positive = 1
            scores = [0.4, -0.1, 0.2, 0.3, 0.2, -0.2, 1.1, 0.25, -0.1]
            obs = np.array([0.0] * 7 + scores, dtype=np.float32)[:, None]
            expected = [0, 0, 0, 1, 1, 0, 1, 1, 0] + [0] * 7
            for block in (1, 3, 64):
                actions, advantage = agent.rollout(obs, block=block)
                np.testing.assert_array_equal(actions, expected)
                np.testing.assert_allclose(advantage[:len(scores)], scores)
            spans, rollout = agent.predict_spans(obs, len(obs) * STEP)
            np.testing.assert_array_equal(rollout['action'], expected)
            assert [(start, end) for start, end, _ in spans] == [(3 * STEP, 5 * STEP - 1), (6 * STEP, 8 * STEP - 1)]
            for t in range(len(scores)):
                _, prefix = agent.predict_spans(obs[:t + 8], (t + 8) * STEP)
                np.testing.assert_array_equal(prefix['action'][:t + 1], rollout['action'][:t + 1])
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_mirrored_dt_rollout_uses_one_causal_action_history(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import numpy as np
            import torch

            from models.rl_deep.dt import DecisionTransformerAgent, DTConfig
            from models.rl_fqi.mdp import STEP

            class ReadLastObservation(torch.nn.Module):
                def forward(self, states, previous, returns):
                    signal, lower, upper = states[..., -3:].unbind(dim=-1)
                    score = signal + 2 * lower + upper + 0.4 * previous
                    return torch.stack([torch.zeros_like(score), score], dim=-1)

            columns = ['signal', 'angle_rad_s_min', 'angle_rad_s_max']
            config = DTConfig(window_steps=8, context_steps=4, bout_open_margin=0.7, mirror_inference=1)
            agent = DecisionTransformerAgent(config, columns=columns)
            agent.mean, agent.std = np.zeros(3, np.float32), np.ones(3, np.float32)
            agent.nets = {'dt': ReadLastObservation()}
            scores = np.array([0.3, 0.6, 1.0, 0.4, 0.2, -0.6, 0.4, 1.1, 0.25, -0.6])
            obs = np.zeros((len(scores) + 7, 3), dtype=np.float32)
            obs[7:] = np.column_stack([scores + 1, np.full(len(scores), -0.5), np.full(len(scores), 1.5)])

            spans, rollout = agent.predict_spans(obs, len(obs) * STEP)
            expected = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0] + [0] * 7
            np.testing.assert_array_equal(rollout['action'], expected)
            np.testing.assert_allclose(rollout['advantage'][:len(scores)],
                                       scores + 0.4 * np.array([0] + expected[:len(scores) - 1]), atol=1e-6)
            assert [(start, end) for start, end, _ in spans] == [(2 * STEP, 5 * STEP - 1), (7 * STEP, 9 * STEP - 1)]

            reflected = obs[:, [0, 2, 1]] * np.array([1, -1, -1])
            reflected_actions, reflected_advantage = agent.rollout(reflected, block=1)
            np.testing.assert_array_equal(reflected_actions, rollout['action'])
            np.testing.assert_allclose(reflected_advantage, rollout['advantage'])
            for t in range(len(scores)):
                _, prefix = agent.predict_spans(obs[:t + 8], (t + 8) * STEP)
                np.testing.assert_array_equal(prefix['action'][:t + 1], rollout['action'][:t + 1])

            agent.config.mirror_inference = 0
            assert agent.rollout(obs)[0][0] == 1
            assert agent.rollout(reflected)[0][0] == 0
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_early_stopping_keeps_the_weights_of_the_lowest_validation_loss(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import numpy as np

            from models.rl_deep.dt import DecisionTransformerAgent, DTConfig
            from models.rl_fqi.mdp import Reward
            from tests.test_rl_deep import synthetic_videos

            videos = synthetic_videos(2, steps=1600)
            # A high learning rate and no regularisation, so the validation loss rises early.
            config = DTConfig(context_steps=16, token_width=32, heads=2, blocks=1, updates=6000, batch=16,
                              warmup_updates=20, near_steps=40, dropout=0, weight_decay=0, learning_rate=3e-3,
                              lr_schedule='constant', early_stop_patience=2)
            agent = DecisionTransformerAgent(config, Reward(), ['a', 'b', 'c']).fit(videos[:1], validation=videos[1:])
            stop = agent.early_stop
            assert stop['validation_videos'] == [videos[1].name]
            last = agent.history[-1]['update']
            assert last < 6000 and last - stop['best_update'] == 500, (stop, last)
            losses = {row['update']: row['validation_loss'] for row in agent.history}
            assert stop['best_validation_loss'] == min(losses.values()) == losses[stop['best_update']]

            # The saved model is the one with the kept weights.
            restored = DecisionTransformerAgent.from_state(agent.state())
            a1, d1 = restored.rollout(videos[1].obs[:300])
            a2, d2 = agent.rollout(videos[1].obs[:300])
            np.testing.assert_allclose(d1, d2, atol=1e-5)
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_five_frame_steps_keep_step_rules_in_seconds(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import numpy as np

            from models.rl_deep.dt import DecisionTransformerAgent, DTConfig, bout_length_weights, short_pause_mask
            from models.rl_fqi.mdp import STEP, STEP_SCALE, Reward, step_labels

            assert (STEP, STEP_SCALE) == (5, 3)
            # A 1 s pause (6 steps) between two bouts is short (at most 2 s); a 3 s pause (18 steps) is not.
            labels = np.r_[np.ones(30), np.zeros(6), np.ones(30), np.zeros(18), np.ones(30)]
            mask = short_pause_mask(labels)
            assert mask[30:36].all() and not mask[66:84].any()
            # Bouts shorter than 2 s (12 steps) weigh as a 2 s bout.
            weights = bout_length_weights([np.r_[np.zeros(5), np.ones(3), np.zeros(5), np.ones(12), np.zeros(5)]], 1)[0]
            np.testing.assert_allclose(weights[5:8], weights[13])
            assert len(step_labels([(0, 29)], 30)) == 6
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu',
                                     'CIRCLING_RL_STEP': '5'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])

    def test_monitored_loss_curve_is_logged_without_changing_training(self):
        root = Path(__file__).resolve().parents[1]
        code = dedent('''
            import tempfile
            from pathlib import Path

            import numpy as np
            import torch

            from models.rl_deep.dt import DecisionTransformerAgent, DTConfig
            from models.rl_fqi.mdp import Reward
            from models.rl_fqi.train import write_training_curve
            from tests.test_rl_deep import synthetic_videos

            videos = synthetic_videos(2, steps=1600)
            config = dict(context_steps=16, token_width=32, heads=2, blocks=1, updates=500, batch=16,
                          warmup_updates=20, near_steps=40, dropout=0.2)

            def fitted(monitor, **extra):
                agent = DecisionTransformerAgent(DTConfig(**config, **extra), Reward(), ['a', 'b', 'c'])
                return agent.fit(videos[:1], monitor=monitor)

            # eval_every runs full-video rollouts between updates; they must not change training either.
            plain, watched = fitted(None), fitted(videos[1:], eval_every=250)
            assert [row['loss'] for row in plain.history] == [row['loss'] for row in watched.history[1:]]
            for key, value in plain.nets['dt'].state_dict().items():
                torch.testing.assert_close(watched.nets['dt'].state_dict()[key], value, rtol=0, atol=0)
            assert 'heldout_loss' not in plain.history[0]
            assert [row['update'] for row in watched.history] == [0, 250, 500]
            keys = ('train_eval_loss', 'heldout_loss', 'train_eval_clean_loss', 'heldout_clean_loss')
            for row in watched.history:
                assert all(np.isfinite(row[key]) for key in keys), row
            assert watched.history[-1]['train_eval_loss'] < watched.history[0]['train_eval_loss']
            assert 'heldout_f1@50' not in watched.history[0]
            assert all(0 <= row['heldout_f1@50'] <= 1 for row in watched.history[1:]), watched.history

            # The constant schedule keeps the peak rate after warmup, so training differs from the cosine one.
            constant = fitted(None, lr_schedule='constant')
            assert constant.history[-1]['loss'] != plain.history[-1]['loss']

            with tempfile.TemporaryDirectory() as folder:
                write_training_curve(Path(folder), watched.history, ['held'])
                lines = (Path(folder) / 'training_curve.csv').read_text().splitlines()
                assert set(keys) <= set(lines[0].split(',')), lines[0]
                assert len(lines) == 4 and (Path(folder) / 'training_curve.png').stat().st_size > 0
        ''')
        result = subprocess.run([sys.executable, '-c', code], cwd=root,
                                env={**os.environ, 'PYTHONPATH': str(root), 'RL_DEVICE': 'cpu'},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])


def check_learning(name, network='mlp', mode_encoding='input'):
    """Fit one agent on a synthetic video and check it on another; raises on failure."""
    videos = synthetic_videos()
    reward, columns = Reward(), ['signal', 'smooth', 'noise']
    size = {'network': network, 'hidden': 64, 'token_width': 32, 'heads': 2, 'blocks': 1}
    if name == 'dt':
        agent = DecisionTransformerAgent(DTConfig(context_steps=32, token_width=32, heads=2, blocks=1, updates=5000,
                                                  batch=64, warmup_updates=100, near_steps=80, jitter_frames=15),
                                         reward, columns)
    elif name == 'nfqi':
        agent = NeuralFQI(NFQIConfig(iterations=25, refine_iterations=10, epochs_per_iteration=2, minibatch=512,
                                     near_steps=80, jitter_frames=15, mode_encoding=mode_encoding,
                                     **size), Reward(mismatch_cost=0.0), columns)
    elif name == 'ppo':
        agent = PPOAgent(PPOConfig(total_steps=200_000, n_envs=64, rollout_steps=64, minibatch=1024,
                                   near_steps=80, episode_steps=256, **size), reward, columns)
    else:
        # Without the duration in its input, DDPG needs about 300k steps here (at 150k its spans still stay open).
        agent = DDPGAgent(DDPGConfig(total_steps=300_000, n_envs=32, warmup_steps=5000, batch=256,
                                     near_steps=80, episode_steps=256, **size), reward, columns)
    agent.fit(videos[:1])
    result = held_out_scores(agent, videos[1])
    assert result['frame_f1'] > (0.75 if name == 'ddpg' else 0.85), result
    assert result['f1@50'] > 0.6, result
    restored = type(agent).from_state(agent.state())
    if name == 'dt':
        np.testing.assert_allclose(restored.rollout(videos[1].obs[:200])[1], agent.rollout(videos[1].obs[:200])[1],
                                   atol=1e-4)
    else:
        np.testing.assert_allclose(restored.preference_table(videos[1].obs[:50]),
                                   agent.preference_table(videos[1].obs[:50]), atol=1e-5)
    print(f'{name} {network} {mode_encoding}: frame-F1 {result["frame_f1"]:.3f}, F1@50 {result["f1@50"]:.3f}')


class LearnerTests(unittest.TestCase):
    """Each agent trains in a child process: on macOS, PyTorch and XGBoost (used by the FQI tests)
    load different OpenMP runtimes, and XGBoost then crashes in the same process. The training
    pipelines never load both, because every model runs in its own subprocess."""

    def test_agents_learn_sustained_spans(self):
        root = Path(__file__).resolve().parents[1]
        # The transformer is checked with PPO only: DDPG with it takes about 2 minutes here.
        for name, network, *more in (('ppo', 'mlp'), ('ddpg', 'mlp'), ('ppo', 'transformer'), ('nfqi', 'mlp'),
                                     ('nfqi', 'transformer'), ('nfqi', 'mlp', 'heads'), ('dt', 'transformer')):
            with self.subTest(name=name, network=network, mode_encoding=more):
                result = subprocess.run(
                    [sys.executable, '-c',
                     f'from tests.test_rl_deep import check_learning; check_learning({name!r}, {network!r}, *{more!r})'],
                    cwd=root, env={**os.environ, 'PYTHONPATH': str(root)}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])


if __name__ == '__main__':
    unittest.main()
