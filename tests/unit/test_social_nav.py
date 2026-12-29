"""CPU-only checks for passage geometry, timing, paired trials and local replay."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from basic_utils.social_nav.__main__ import run
from basic_utils.social_nav.passage import (
    HOLD, POLICIES, ROBOT_Y, START, Options, Passage, Track, command, integrate, swept_gap,
)
from basic_utils.social_nav.simulation import Clock, Occupancy, Scene, Walker, compare, simulate


class KinematicsTests(unittest.TestCase):
    def test_limited_motion_in_ten_seconds(self):
        for dt in (.1, .05, .025):
            straight = pivot = (0., 0., 0.)
            for _ in range(round(10 / dt)):
                straight = integrate(straight, 1., 0., dt)
                pivot = integrate(pivot, 0., -2., dt)
            self.assertAlmostEqual(straight[0], .30)
            self.assertEqual(straight[1:], (0., 0.))
            self.assertAlmostEqual(pivot[2], -1.)
            self.assertEqual(pivot[:2], (0., 0.))
        x, y, yaw = integrate((0., 0., 0.), .03, .1, 10.)
        self.assertAlmostEqual(x, .3 * math.sin(1.))
        self.assertAlmostEqual(y, .3 * (1 - math.cos(1.)))
        self.assertAlmostEqual(yaw, 1.)

    def test_pause_advances_walker_on_sim_clock(self):
        trace = []
        row = simulate(Scene(.9, 'fixed', speed=1.), 'stop', Clock(budget_s=5., pause_s=5.),
                       trace=trace.append)
        self.assertEqual(len(trace), 100)
        self.assertTrue(all(step['reason'] == 'pause' for step in trace))
        self.assertAlmostEqual(trace[0]['human_x_m'] - trace[-1]['human_end_x_m'], 5.)
        self.assertEqual(row['progress'], 0.)
        self.assertTrue(row['timeout'])
        self.assertFalse(row['success'])
        self.assertTrue(row['censored'])

    def test_invalid_data(self):
        for invalid in (0., -.1, float('nan'), 1.):
            with self.assertRaises(ValueError):
                Clock(dt=invalid)
        with self.assertRaises(ValueError):
            Clock(pause_s=.011)
        with self.assertRaises(ValueError):
            integrate((0., 0., 0.), math.inf, 0., .1)
        with self.assertRaises(ValueError):
            Passage(.4)
        with self.assertRaises(ValueError):
            simulate(Scene(.9, 'fixed'), None)


class GeometryTests(unittest.TestCase):
    def test_tail_clearance_and_dwell(self):
        gate = Passage(.90)
        enter, clear = gate.interval(START)
        self.assertAlmostEqual(enter, 12.875)
        self.assertAlmostEqual(clear, 47.125)
        self.assertAlmostEqual(clear - enter, (.6 + .4275) / .03)
        self.assertAlmostEqual(gate.interval(START, .015)[1], 2 * clear)
        self.assertAlmostEqual(gate.interval(.6, dwell_s=5.)[1], 12.125)
        self.assertEqual(gate.interval(1.), (0., 0.))
        self.assertFalse(gate.occupied(gate.entry))
        self.assertTrue(gate.occupied(-.2))
        self.assertTrue(gate.occupied(.8))
        self.assertFalse(gate.occupied(gate.clear))

    def test_connected_gap_and_forecast(self):
        gate, wide = Passage(.90), Passage(2.10)
        self.assertAlmostEqual(gate.free_width(), .422)
        self.assertAlmostEqual(gate.free_width(0.), .242)
        self.assertAlmostEqual(wide.free_width(), 1.022)
        self.assertEqual(wide.cost(START, 1.), 0.)
        self.assertEqual(gate.cost(START, 0.), 0.)
        self.assertAlmostEqual(gate.cost(START, .5, dwell_s=5.), .5 * .156 * 39.25)
        self.assertAlmostEqual(gate.cost(START, 1., clearance=False), .156 * 2.)
        self.assertAlmostEqual(wide.cost(START, 1., width=False), 34.25)

    def test_sweep_between_clear_endpoints_and_corner_tangency(self):
        # Neither endpoint hits. A frame-only check would miss the crossing.
        self.assertLess(swept_gap(0., 0., (-1., ROBOT_Y), (1., ROBOT_Y)), 0.)
        self.assertLess(swept_gap(-1., 1., (0., ROBOT_Y), (0., ROBOT_Y)), 0.)
        corner = (.21375 + .12, ROBOT_Y + .208 + .16)
        self.assertAlmostEqual(swept_gap(0., 0., corner, corner), 0.)
        self.assertAlmostEqual(swept_gap(0., 0., (-1., .55), (1., .55)), .322)

    def test_gate_exit_alone_does_not_release_walker(self):
        walker = Walker(Scene(.9, 'reactive'))
        list(walker.step(0., 15., None))
        self.assertFalse(Passage(.9).occupied(.82))
        self.assertTrue(walker.must_wait(.82))
        self.assertFalse(walker.must_wait(1.2))
        self.assertFalse(walker.must_wait(HOLD))

    def test_stationary_tail_and_width_charge(self):
        meter = Occupancy()
        meter.update(Passage(.9), 0., 5., .8, .8, 1.)
        meter.update(Passage(.9), 5., 4., .82, .82, 1.)
        self.assertEqual(meter.occupied_s, 5.)
        self.assertEqual(meter.stationary_s, 5.)
        self.assertAlmostEqual(meter.width_cost_s, .78)
        self.assertIsNone(meter.cleared_s)


class TrialTests(unittest.TestCase):
    def test_empty_and_injected_delay(self):
        for width in (.9, 2.1):
            result = compare(Scene(width, 'none'))
            self.assertIsNone(result['no_car'])
            for row in result['policies'].values():
                self.assertTrue(row['success'])
                self.assertEqual(row['progress'], 1.)
                self.assertAlmostEqual(row['goal_s'], 60.)
                self.assertAlmostEqual(row['entered_s'], 12.875)
                self.assertAlmostEqual(row['cleared_s'], 47.125)
                self.assertAlmostEqual(row['occupied_s'], 34.25)
                self.assertAlmostEqual(row['blocked_s'], 34.25 if width == .9 else 0.)
                self.assertEqual(row['width_cost_s'], 0.)
                self.assertIsNone(row['delay_s'])
        row = simulate(Scene(.9, 'none'), 'outside', Clock(pause_start_s=20., pause_s=5.))
        self.assertAlmostEqual(row['stationary_s'], 5.)
        self.assertAlmostEqual(row['occupied_s'], 39.25)
        self.assertAlmostEqual(row['cleared_s'], 52.125)
        self.assertAlmostEqual(row['goal_s'], 65.)

    def test_fixed_same_trajectory_even_on_contact_no_delay(self):
        traces = {key: [] for key in POLICIES}
        result = compare(Scene(.9, 'fixed'), traces={k: v.append for k, v in traces.items()})
        self.assertIsNone(result['no_car'])
        paths = [[(r['t_s'], r['human_x_m'], r['human_y_m'])
                  for r in trace if r['human_x_m'] is not None] for trace in traces.values()]
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(paths[1], paths[2])
        for name, row in result['policies'].items():
            self.assertIsNone(row['delay_s'])
            self.assertIsNone(row['walker_wait_s'])
            self.assertEqual(row['collision'], name != 'outside')
            self.assertEqual(row['success'], name == 'outside')
            self.assertGreater(row['intrusion_s'], 0.)
            self.assertEqual(row['progress'], 1.)
        held = [r for r in traces['outside'] if r['reason'] == 'yield']
        self.assertTrue(held)
        for r in held:
            self.assertAlmostEqual(r['x_m'], HOLD)
            self.assertEqual(r['free_m'], .9)
            self.assertEqual(r['v_mps'], 0.)

    def test_reactive_pair_and_censored_deadlock(self):
        result = compare(Scene(.9, 'reactive'))
        base = result['no_car']
        self.assertAlmostEqual(base['passed_s'], (7.5 + math.hypot(.9, .37) + .6 + 1.) / .5)
        stop, predict, outside = (result['policies'][p] for p in POLICIES)
        self.assertTrue(stop['censored'] and stop['timeout'])
        self.assertIsNone(stop['delay_s'])
        self.assertIsNone(stop['cleared_s'])
        self.assertAlmostEqual(stop['occupied_s'], 90. - 12.875)
        self.assertLess(stop['progress'], .5)
        self.assertGreater(stop['stationary_s'], 60.)
        for row in (predict, outside):
            self.assertTrue(row['success'])
            self.assertAlmostEqual(row['delay_s'], row['passed_s'] - base['passed_s'])
            self.assertAlmostEqual(row['delay_s'], row['walker_wait_s'])
        self.assertGreater(predict['delay_s'], 40.)
        self.assertEqual(outside['delay_s'], 0.)
        self.assertGreater(outside['goal_s'], predict['goal_s'])
        self.assertAlmostEqual(outside['stationary_s'], 0.)
        self.assertGreater(predict['width_cost_s'], outside['width_cost_s'])

    def test_late_arrival_cannot_be_seen_before_departure(self):
        for model in ('fixed', 'reactive'):
            result = compare(Scene(.90, model, 30.))
            rows = result['policies']
            self.assertEqual(rows['predict'], rows['outside'])
            self.assertEqual(rows['outside']['collision'], model == 'fixed')
            self.assertEqual(rows['outside']['yield_s'], 0.)
            self.assertAlmostEqual(rows['outside']['entered_s'], 12.875)
        result = compare(Scene(.90, 'reactive', 30.), Clock(budget_s=40.))
        self.assertTrue(result['no_car']['censored'])
        self.assertTrue(all(row['delay_s'] is None for row in result['policies'].values()))

    def test_wide_and_independent_switches(self):
        scene = Scene(2.1, 'reactive')
        rows = compare(scene)['policies']
        for row in rows.values():
            self.assertEqual(row['delay_s'], 0.)
            self.assertTrue(row['success'])
            self.assertEqual(row['blocked_s'], 0.)
        self.assertGreater(rows['stop']['stopped_s'], 0.)
        self.assertEqual(rows['outside']['stopped_s'], 0.)
        self.assertGreater(simulate(scene, 'outside', options=Options(width=False))['yield_s'], 0.)
        scene = Scene(.9, 'reactive')
        for options in (Options(yield_outside=False), Options(clearance=False)):
            self.assertEqual(simulate(scene, 'outside', options=options), simulate(scene, 'predict'))
        approaching = Track(1., ROBOT_Y, -.5, 0.)
        self.assertEqual(command('predict', Passage(.9), 0., approaching, .05, Options())[0], 0.)
        self.assertGreater(command('predict', Passage(.9), 0., approaching, .05,
                                   Options(prediction=False))[0], 0.)
        for policy in POLICIES:
            self.assertEqual(command(policy, Passage(.9), 0., Track(.45, ROBOT_Y, -.5, 0.),
                                     .05, Options(prediction=False))[1], 'brake')

    def test_control_rate_sensitivity(self):
        reference = compare(Scene(.9, 'reactive'))['policies']
        for dt in (.1, .025):
            rows = compare(Scene(.9, 'reactive'), Clock(dt))['policies']
            for name, row in rows.items():
                for key in ('censored', 'collision', 'success'):
                    self.assertEqual(row[key], reference[name][key])
                for key in ('goal_s', 'entered_s', 'cleared_s', 'passed_s', 'delay_s', 'stationary_s'):
                    if row[key] is not None:
                        self.assertAlmostEqual(row[key], reference[name][key], delta=.10001)

    def test_local_replay_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'trials'
            args = (Clock(budget_s=1.), Options(), .5)
            report = run(directory, *args)
            self.assertEqual(report, json.loads((directory / 'report.json').read_text()))
            self.assertEqual(len(report['trials']), 10)
            self.assertEqual(len(list(directory.glob('*_no_car.csv'))), 4)
            with (directory / 'metrics.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 30)
            with self.assertRaises(FileExistsError):
                run(directory, *args)
