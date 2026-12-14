"""Synthetic transition and checkpoint tests for baseline adapters."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from total_demography import baselines


class Fixture:
    def __init__(self, seed):
        self.seed = seed
        self.year = 0
        generator = np.random.default_rng(seed)
        self.levels = generator.uniform(-0.7, 0.1, size=(18, 8)).astype(np.float32)
        self.preferences = generator.dirichlet(np.arange(1, 9), size=18).astype(np.float32)

    def obs(self):
        return np.concatenate([self.levels, self.preferences, np.zeros_like(self.levels)], axis=1)

    def step(self, action):
        assert action.shape == (18, 8)
        assert np.isfinite(action).all() and (action >= 0).all()
        np.testing.assert_allclose(action.sum(axis=1), 1, atol=1e-6)
        reward = (action * self.preferences * (1 - 0.4 * self.levels)).sum(axis=1)
        reward += 0.04 * np.roll(action[:, 0], 1)
        self.levels += 0.08 * action
        self.year += 1
        return reward

    def clone(self):
        clone = Fixture(self.seed)
        clone.levels = self.levels.copy()
        clone.year = self.year
        return clone


def assert_state_equal(test, left, right):
    if torch.is_tensor(left):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_state_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for first, second in zip(left, right):
            assert_state_equal(test, first, second)
    else:
        test.assertEqual(left, right)


class AdaptersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_resume_and_loaded_policy(self):
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch)
            for name in baselines.NAMES:
                with self.subTest(name=name):
                    baseline = baselines.run(name, Fixture, base / 'continuous', steps=32)
                    initial = baselines.run(name, Fixture, base / 'resumed', steps=16)
                    resumed = baselines.run(name, Fixture, base / 'resumed', steps=32)
                    self.assertEqual(resumed['status'], 'completed')
                    self.assertEqual(initial['steps'], 16)
                    self.assertEqual(resumed['steps'], 32)
                    self.assertEqual(resumed['curve'], baseline['curve'])
                    for directory in ('continuous', 'resumed'):
                        policy = baselines.load(name, base / directory)
                        env = Fixture(85)
                        for _ in range(8):
                            actions = policy(env)
                            self.assertEqual(env.year, _)
                            if name in ('HAPPO', 'IPPO', 'Double Dueling DQN'):
                                self.assertTrue(np.isin(actions, [0, 1]).all())
                            env.step(actions)
                    first = torch.load(base / 'continuous' / baseline['checkpoint'], weights_only=True)
                    second = torch.load(base / 'resumed' / resumed['checkpoint'], weights_only=True)
                    assert_state_equal(self, first, second)
                    if name in baselines.NAMES[:5]:
                        self.assertTrue(resumed['trained'])
                        self.assertGreater(resumed['policy_updates'], 0)

    def test_insufficient_training_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory() as scratch:
            for name in ('MADDPG', 'MATD3', 'Double Dueling DQN'):
                summary = baselines.run(name, Fixture, Path(scratch), steps=8)
                self.assertEqual(summary['status'], 'insufficient_steps')
                self.assertFalse(summary['trained'])
                with self.assertRaises(ValueError):
                    baselines.load(name, Path(scratch))

    def test_deadline_keeps_only_committed_episodes(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            clock = [0]

            class Interrupted(Fixture):
                def step(self, action):
                    clock[0] += 1
                    return super().step(action)

            with patch.object(time, 'monotonic', side_effect=lambda: clock[0]):
                first = baselines.run('HAPPO', Interrupted, scratch / 'partial', steps=16, deadline=12)
            self.assertEqual(first['status'], 'deadline_reached')
            self.assertEqual(first['steps'], 8)
            resumed = baselines.run('HAPPO', Fixture, scratch / 'partial', steps=16)
            full = baselines.run('HAPPO', Fixture, scratch / 'full', steps=16)
            self.assertEqual(resumed['curve'], full['curve'])

    def test_matd3_updates_actor_every_second_critic_step(self):
        with tempfile.TemporaryDirectory() as scratch:
            summary = baselines.run('MATD3', Fixture, Path(scratch), steps=24)
            critic_updates = 24 - baselines.BATCH + 1
            self.assertEqual(summary['policy_updates'], critic_updates // 2)
            self.assertEqual(summary['gradient_updates'], critic_updates + critic_updates // 2)
            self.assertIn('actor_loss', summary['curve'][-1])

    def test_mpc_plans_for_a_delayed_reward_without_executing_a_live_step(self):
        class Delayed:
            def __init__(self):
                self.previous = np.zeros(18)

            def obs(self):
                obs = np.zeros((18, 24), dtype=np.float32)
                obs[:, 8:10] = [0.6, 0.4]
                return obs

            def step(self, action):
                reward = self.previous.copy()
                self.previous = action[:, 1].copy()
                return reward

            def clone(self):
                clone = Delayed()
                clone.previous = self.previous.copy()
                return clone

        with tempfile.TemporaryDirectory() as scratch:
            env = Delayed()
            control = baselines.load('Rule-Based', scratch)(env)
            mpc = baselines.load('MPC', scratch)
            proposed = mpc(env)
            self.assertTrue((proposed[:, 1] > control[:, 1]).all())
            for _ in range(10):
                np.testing.assert_array_equal(mpc(env), proposed)
            self.assertTrue((env.previous == 0).all())


if __name__ == '__main__':
    unittest.main()
