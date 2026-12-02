"""Decision-process, reward and learner tests for the Boosted FQI agent."""

import unittest

import numpy as np

from evaluation.metrics import evaluate_video
from models.rl_fqi.fqi import (BoostedFQI, Config, Video, kept_steps, look_ahead, random_states, state_inputs,
                               window_columns)
from models.rl_fqi.mdp import (STEP, Reward, action_spans, best_iou, expert_states, merged_spans,
                               greedy_rollout, jitter_spans, rewards, step_labels, transition)


class DecisionProcessTests(unittest.TestCase):
    def test_step_labels_use_inclusive_frames_and_partial_last_step(self):
        labels = step_labels([(15, 29), (40, 44)], 50)
        np.testing.assert_allclose(labels, [0, 1, 5 / 15, 0])
        self.assertEqual(len(step_labels([], 31)), 3)
        self.assertAlmostEqual(step_labels([(30, 30)], 31)[-1], 1.0)

    def test_jitter_moves_boundaries_within_limits(self):
        spans = np.array([[100, 199], [1000, 1999], [5000, 5011], [5500, 5501]])
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(jitter_spans(spans, 6000, 0, rng), spans)
        moved = np.array([jitter_spans(spans, 6000, 30, rng) for _ in range(500)])
        shift = moved - spans
        # Normal shifts (sd 30) truncated to min(JITTER_LIMIT = 60, length // 4) frames: 25, 60, 3 and 0 here.
        self.assertTrue(np.all(np.abs(shift).max(axis=0) <= [[25, 25], [60, 60], [3, 3], [0, 0]]))
        self.assertTrue(np.all(np.abs(shift[:, 1]).max(axis=0) >= 50))
        self.assertTrue(np.all(np.abs(shift[:, 1].mean(axis=0)) < 4))
        self.assertTrue(np.all((shift[:, 1].std(axis=0) > 22) & (shift[:, 1].std(axis=0) < 30)))
        self.assertTrue(np.all(moved[..., 1] - moved[..., 0] + 1 >= (spans[:, 1] - spans[:, 0] + 1) // 2))
        for seed in range(20):  # clipped to the video
            edge = jitter_spans([[0, 99], [120, 199]], 200, 30, np.random.default_rng(seed))
            self.assertTrue(edge.min() >= 0 and edge.max() <= 199)
        video = Video.from_spans('v', np.zeros((400, 1)), 6000, spans.tolist())
        jittered = video.jittered(15, np.random.default_rng(2))
        np.testing.assert_allclose(jittered.labels, step_labels(jittered.spans, 6000))
        self.assertIs(video.jittered(0, rng), video)

    def test_expert_states_track_previous_label_and_run_length(self):
        mode, duration = expert_states([0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(mode, [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(duration, [1, 1, 2, 1, 2, 3])

    def test_transition_and_agent_input(self):
        mode, duration = transition(np.array([0, 0, 1, 1]), np.array([5, 5, 7, 7]), np.array([0, 1, 1, 0]))
        np.testing.assert_array_equal(mode, [0, 1, 1, 0])
        np.testing.assert_array_equal(duration, [6, 1, 8, 1])
        # The agent sees the window and the mode only; the duration changes nothing.
        x = state_inputs(np.ones((2, 3)), np.array([0, 1]), np.array([1, 500]))
        np.testing.assert_array_equal(x, [[1, 1, 1, 0], [1, 1, 1, 1]])

    def test_best_iou_over_several_overlapping_spans(self):
        spans = np.array([[0, 9], [20, 29], [40, 79]])
        np.testing.assert_allclose(best_iou([0, 20, 40, 100, 0], [9, 24, 59, 110, 79], spans),
                                   [1.0, 0.5, 0.5, 0.0, 0.5])

    def test_rewards_score_frames_and_closed_spans(self):
        labels = step_labels([(30, 74)], 150)  # steps 2-4 circling, 10 steps
        spans = np.array([[30, 74]])
        reward = Reward(step_reward=1, switch_cost=0.5, match_bonus=10, mismatch_cost=4)
        t = np.array([2, 0, 5, 5, 9, 9])
        mode = np.array([0, 0, 1, 1, 1, 0])
        duration = np.array([3, 1, 3, 1, 2, 9])
        action = np.array([1, 1, 0, 0, 1, 0])
        # opening on a circling step; opening on background; closing the exact span (on a background
        # step); closing a 1-step span (IoU 1/3); a span still open at the last step (steps 7-9, no overlap,
        # no change); background on background. Every step earns +1 if its label is right and -1 if wrong;
        # opening and closing each pay the 0.5 switch cost.
        np.testing.assert_allclose(rewards(t, mode, duration, action, labels, spans, 150, reward),
                                   [1 - 0.5, -1 - 0.5, 1 + 10 - 0.5, 1 - 4 - 0.5, -1 - 4, 1])
        self.assertEqual(Reward().match_bonus, 0.0)

    def test_no_overlap_rule_penalises_only_spans_that_miss_every_annotation(self):
        labels = step_labels([(30, 74)], 150)
        spans = np.array([[30, 74]])
        reward = Reward(step_reward=1, switch_cost=0.5, match_bonus=10, mismatch_cost=4, mismatch_rule='no_overlap')
        t, mode = np.array([5, 5, 9]), np.array([1, 1, 1])
        duration, action = np.array([3, 1, 2]), np.array([0, 0, 1])
        # exact span: bonus; 1-step span with IoU 1/3: no penalty now; open span at the end with no overlap: penalty
        np.testing.assert_allclose(rewards(t, mode, duration, action, labels, spans, 150, reward),
                                   [1 + 10 - 0.5, 1 - 0.5, -1 - 4])
        with self.assertRaises(ValueError):
            rewards(t, mode, duration, action, labels, spans, 150, Reward(mismatch_rule='other'))

    def test_miss_cost_charges_each_completely_missed_span_once_at_its_last_step(self):
        from models.rl_deep.dt import trajectory_states
        from models.rl_fqi.mdp import missed_span_end

        rng = np.random.default_rng(0)
        frames = 40 * STEP
        for _ in range(200):
            # Random merged spans (some share a step) and random actions with long background runs.
            starts = np.sort(rng.choice(frames - 20, size=rng.integers(1, 6), replace=False))
            spans = merged_spans([(s, min(frames - 1, s + int(rng.integers(0, 3 * STEP)))) for s in starts])
            actions = (rng.random(40) < rng.choice([0.05, 0.3])).astype(np.int8)
            mode, duration = trajectory_states(actions)
            t = np.arange(40)
            got = missed_span_end(t, mode, duration, actions, spans)
            expected = np.zeros(40, dtype=bool)
            first_of = {}
            for s, e in spans:
                first_of[e // STEP] = min(first_of.get(e // STEP, e // STEP), s // STEP)
            for last, first in first_of.items():
                expected[last] = not actions[first:last + 1].any()
            np.testing.assert_array_equal(got, expected)
            labels = step_labels(spans, frames)
            base = rewards(t, mode, duration, actions, labels, spans, frames, Reward())
            charged = rewards(t, mode, duration, actions, labels, spans, frames, Reward(miss_cost=7))
            np.testing.assert_allclose(base - charged, 7 * expected, atol=1e-5)
        self.assertEqual(Reward().miss_cost, 0.0)

    def test_no_overlap_cost_adds_to_the_mismatch_cost_of_false_spans_only(self):
        labels = step_labels([(30, 74)], 150)  # annotated steps 2-4 of 10
        spans = np.array([[30, 74]])
        base = Reward(step_reward=1, switch_cost=0.5, match_bonus=0, mismatch_cost=4)
        extra = Reward(step_reward=1, switch_cost=0.5, match_bonus=0, mismatch_cost=4, no_overlap_cost=6)
        # closing the exact span (IoU 1), a 1-step span inside it (IoU 1/3), a 2-step span with no overlap
        t, mode = np.array([5, 3, 8]), np.array([1, 1, 1])
        duration, action = np.array([3, 1, 2]), np.array([0, 0, 0])
        difference = (rewards(t, mode, duration, action, labels, spans, 150, base)
                      - rewards(t, mode, duration, action, labels, spans, 150, extra))
        np.testing.assert_allclose(difference, [0, 0, 6])
        self.assertEqual(Reward().no_overlap_cost, 0.0)

    def test_background_reward_zero_rewards_positive_labels_only(self):
        labels = step_labels([(15, 29), (40, 44)], 50)  # circling fractions 0, 1, 1/3, 0
        t = np.array([0, 0, 1, 1, 2, 2])
        action = np.array([0, 1, 0, 1, 0, 1])
        mode, duration = action.copy(), np.full(6, 5)  # no switch: only the step reward
        reward = Reward(switch_cost=0, mismatch_cost=0, background_reward=0)
        # background step: 0 / -1; circling step: -1 / +1; one-third circling: -1/3 / 2/3 - 1/3
        np.testing.assert_allclose(rewards(t, mode, duration, action, labels, np.zeros((0, 2)), 50, reward),
                                   [0, -1, -1, 1, -1 / 3, -1 / 3], atol=1e-6)
        default = rewards(t, mode, duration, action, labels, np.zeros((0, 2)), 50, Reward(switch_cost=0, mismatch_cost=0))
        np.testing.assert_allclose(default, [1, -1, -1, 1, 1 / 3, -1 / 3], atol=1e-6)
        self.assertEqual(Reward().background_reward, 1.0)

    def test_step_reward_is_symmetric_in_the_label(self):
        labels = step_labels([(15, 29), (40, 44)], 50)  # circling fractions 0, 1, 1/3, 0
        reward = Reward(switch_cost=0, mismatch_cost=0)
        t = np.array([0, 1, 2])
        for mode in (0, 1):
            m = np.full(3, mode)
            circling = rewards(t, m, np.full(3, 1), np.ones(3, dtype=int), labels, np.array([[15, 29]]), 50, reward)
            background = rewards(t, m, np.full(3, 1), np.zeros(3, dtype=int), labels, np.array([[15, 29]]), 50, reward)
            np.testing.assert_allclose(circling, [-1, 1, -1 / 3])
            np.testing.assert_allclose(background, -circling)

    def test_look_ahead_window_covers_the_next_60_frames(self):
        obs = np.arange(10, dtype=np.float32).reshape(5, 2)
        window = look_ahead(obs, np.array([0, 3]), 4)
        np.testing.assert_array_equal(window[0], np.arange(8))
        np.testing.assert_array_equal(window[1, :4], [6, 7, 8, 9])
        self.assertTrue(np.isnan(window[1, 4:]).all())
        self.assertEqual(Config().window_steps * STEP, 60)
        self.assertEqual(window_columns(['a', 'b'], 2), ['a@+0', 'b@+0', 'a@+15', 'b@+15'])

    def test_rollout_and_spans(self):
        q = np.zeros((6, 2, 2))
        q[1:4, 0, 1] = 1  # open from mode 0
        q[1:4, 1, 1] = 1  # stay open
        actions, modes, durations, advantage = greedy_rollout(q)
        np.testing.assert_array_equal(actions, [0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(modes, [0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(durations, [1, 2, 1, 2, 3, 1])
        self.assertEqual(action_spans(actions, 6 * STEP - 3), [(15, 59, 1, 3)])
        self.assertEqual(action_spans([1, 0, 1], 40), [(0, 14, 0, 0), (30, 39, 2, 2)])

    def test_sampling_keeps_near_steps_and_reweights_the_rest(self):
        labels = np.zeros(2000)
        labels[1000:1010] = 1
        config = Config(near_steps=50, background_keep=0.25)
        index, weight = kept_steps(labels, config, np.random.default_rng(0))
        self.assertTrue(set(range(950, 1060)) <= set(index.tolist()))
        self.assertIn(1999, index)
        far = ~np.isin(index, np.arange(950, 1060))
        self.assertTrue(np.all(weight[far] == 4.0) and np.all(weight[~far] == 1.0))
        reviewed = np.zeros(2000, dtype=bool)
        reviewed[100:120] = True
        index, weight = kept_steps(labels, config, np.random.default_rng(0), reviewed)
        self.assertTrue(set(range(100, 120)) <= set(index.tolist()))
        self.assertTrue(np.all(weight[np.isin(index, np.arange(100, 120))] == 1.0))
        video = Video.from_spans('v', np.zeros((10, 1)), 10 * STEP, [(15, 29)], negatives=[(0, 44), (140, 149)])
        np.testing.assert_array_equal(video.reviewed, [1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        mode, duration = random_states(np.array([0, 1, 5, 5, 5]), Config(), np.random.default_rng(1))
        self.assertEqual(mode[0], 0)
        self.assertTrue(np.all(np.where(mode == 1, duration <= np.array([0, 1, 5, 5, 5]), True)))


class LearnerTests(unittest.TestCase):
    def test_agent_recovers_sustained_spans_from_noisy_features(self):
        rng = np.random.default_rng(3)
        videos = []
        for index in range(2):
            steps = 3000
            spans = []
            for start in rng.choice(np.arange(50, steps - 100, 120), 12, replace=False):
                length = int(rng.integers(20, 60))
                spans.append((int(start) * STEP, (int(start) + length) * STEP - 1))
            labels = step_labels(spans, steps * STEP)
            signal = labels + rng.normal(0, 0.6, steps)
            # Short distractor bursts that look like circling for 1-3 steps.
            for burst in rng.choice(steps - 3, 40, replace=False):
                signal[burst:burst + int(rng.integers(1, 4))] += 1.0
            obs = np.column_stack([signal, np.convolve(signal, np.ones(5) / 5, 'same'), rng.normal(size=steps)])
            videos.append(Video.from_spans(f'v{index}', obs, steps * STEP, spans))
        config = Config(iterations=25, refine_iterations=10, trees_per_iteration=15, near_steps=80,
                        xgb={**Config().xgb, 'nthread': 2})
        agent = BoostedFQI(config, Reward(), ['signal', 'smooth', 'noise']).fit(videos[:1])
        self.assertEqual(len(agent.boosters[0]), 35)
        self.assertLess(agent.history[-1]['bellman_residual'], agent.history[0]['bellman_residual'])
        held_out = videos[1]
        spans, rollout = agent.predict_spans(held_out.obs, held_out.frame_count)
        result = evaluate_video([tuple(s) for s in held_out.spans.tolist()], [(s, e) for s, e, _ in spans],
                                held_out.frame_count)
        # A per-step threshold on the smoothed feature fragments spans (F1@50 about 0.3 here).
        threshold = action_spans(held_out.obs[:, 1] > 0.5, held_out.frame_count)
        baseline = evaluate_video([tuple(s) for s in held_out.spans.tolist()], [(s, e) for s, e, _, _ in threshold],
                                  held_out.frame_count)
        self.assertGreater(result['frame_f1'], 0.85)
        self.assertGreater(result['f1@50'], 0.6)
        self.assertGreater(result['f1@50'], baseline['f1@50'] + 0.2)
        self.assertTrue(all(0 < c < 1 for _, _, c in spans))
        restored = BoostedFQI.from_state(agent.state())
        np.testing.assert_array_equal(restored.act(held_out.obs)[0], rollout['action'])


if __name__ == '__main__':
    unittest.main()
