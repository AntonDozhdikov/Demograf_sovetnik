"""Short tests for the full MAPPO curriculum and episode-boundary resume."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from total_demography import marl
from total_demography.common import read


def fixture():
    pop = [750_000 + i * 31_000 for i in range(25)]
    row = dict(pop=pop, births=[n * .011 for n in pop], deaths=[n * .014 for n in pop],
               salary=[58_000 + 900 * i for i in range(25)],
               net=[20 * i - 250 for i in range(25)], grp=[n * 570_000 for n in pop])
    years = ['2018', '2020', '2023']
    return dict(row, year=2026, names=[f'Территория {i}' for i in range(25)],
                revenue=[n * .13 for n in row['grp']], history_starts=years,
               history={y: row for y in years}, edu_od=[[0] * 25 for _ in range(25)])


class MappoTest(unittest.TestCase):
    def test_kl_stop_counts_only_applied_updates(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            policy = marl.Hierarchy()
            world = marl.base_world(fixture(), 73)
            rollout, _, _ = marl.collect(policy, world, 4, phase=3)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=.5)
            result = marl.optimize(policy, optimizer, rollout, {'gamma': .982})
        self.assertGreater(result['kl'], .035)
        self.assertEqual(result['epochs'], 1)
        self.assertTrue(all(float(state['step']) == 1 for state in optimizer.state.values()))

    def test_curriculum_resume_and_early_stop(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        data = fixture()
        cfg = dict(seed=73, gamma=.982, mode='FULL_BUDGETED_12H', marl_max_episodes=8)
        with tempfile.TemporaryDirectory() as directory:
            continuous, resumed = (Path(directory) / name for name in ('continuous', 'resumed'))
            expected = marl.train(data, continuous, cfg, time.monotonic() + 120, lambda *_: None)
            self.assertEqual(expected['years'], 96)
            self.assertEqual(expected['reload_year'], 2027)
            self.assertFalse(expected['trained'])
            self.assertEqual(set(expected['holdout']['returns']), {'fixed', 'untrained', 'best', 'last'})
            deadline = time.monotonic() + 120
            interrupted = False

            def stop_after_four(episode, *_):
                nonlocal interrupted
                if episode == 4:
                    interrupted = True

            clock = SimpleNamespace(monotonic=lambda: deadline if interrupted else time.monotonic())
            with patch.object(marl, 'time', clock):
                partial = marl.train(data, resumed, cfg, deadline, stop_after_four)
            self.assertEqual((partial['status'], partial['episodes']), ('deadline', 4))
            actual = marl.train(data, resumed, cfg, time.monotonic() + 120, lambda *_: None)
            self.assertEqual(expected, actual)
            curve = read(resumed / 'curve.json')
            self.assertEqual(curve, read(continuous / 'curve.json'))
            self.assertEqual([x['curriculum'] for x in curve['train']], marl.CURRICULUM)
            self.assertEqual(read(resumed / 'reference.json'), read(continuous / 'reference.json'))
            for name in ('best.safetensors', 'last.safetensors'):
                actual_weights = marl.load(resumed / name).state_dict()
                for key, weight in marl.load(continuous / name).state_dict().items():
                    self.assertTrue(torch.equal(actual_weights[key], weight), key)

            path = resumed / 'state.pt'
            state = torch.load(path, weights_only=True)
            state.update(target=9, stale=7, best=10.)
            # Resume the saved state one episode before its eligible stopping boundary.
            torch.save(state, path)
            finished = marl.train(data, resumed, cfg, time.monotonic() + 120, lambda *_: None)
            self.assertEqual((finished['status'], finished['episodes']), ('early_stopping', 9))
            finished_again = marl.train(data, resumed, cfg, time.monotonic() + 120,
                                        lambda *args: self.fail(f'unexpected rollout {args[0]}'))
            self.assertEqual(finished, finished_again)
