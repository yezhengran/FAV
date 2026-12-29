"""Deterministic paired P0 trials. No wall clock, devices, model or Habitat imports."""
from dataclasses import dataclass
from math import dist, isfinite
from typing import Optional

from .passage import (EPS, GOAL, POLICIES, REQUIRED_WIDTH, ROBOT_Y, START, Options,
                      Passage, Track, command, demand, integrate, swept_gap)


@dataclass(frozen=True)
class Scene:
    width: float
    walker: str
    departure_s: float = 0.
    speed: float = .5

    def __post_init__(self):
        if (self.walker not in ('none', 'fixed', 'reactive') or not .90 <= self.width <= 3.
                or not 0 < self.speed <= 2. or not 0 <= self.departure_s < float('inf')):
            raise ValueError('Invalid scene')


@dataclass(frozen=True)
class Clock:
    dt: float = .05
    budget_s: float = 90.
    pause_start_s: float = 0.
    pause_s: float = 0.

    def ticks(self, seconds):
        steps = seconds / self.dt
        if not isfinite(steps) or seconds < 0 or abs(steps - round(steps)) > EPS:
            raise ValueError('Use nonnegative whole ticks')
        return round(steps)

    def __post_init__(self):
        if not .005 <= self.dt <= .1 or self.ticks(self.budget_s) < 1:
            raise ValueError('Invalid clock')
        if self.ticks(self.pause_start_s) + self.ticks(self.pause_s) > self.ticks(self.budget_s):
            raise ValueError('Pause outside budget')


class Walker:
    """Arclength along a fixed route, optionally waiting at the vestibule."""

    def __init__(self, scene):
        lane = min(.55, scene.width / 2 - .27)
        # Same endpoints and preferred side in every trial. Corners clear the walls.
        self.path = [(9., .55), (1.5, .55), (.60, lane), (0., lane), (-.80, .78)]
        self.xy = self.path[0]
        self.leg = 0
        self.scene = scene
        self.passed_s = None
        self.wait_s = 0.
        self.velocity = (-scene.speed, 0.)

    def observe(self, t):
        if self.passed_s is None and t + EPS >= self.scene.departure_s:
            return Track(*self.xy, *self.velocity)
        return None

    def must_wait(self, robot_x):
        # Independent of policy and width cost. Even after the tail clears,
        # the body can still obstruct the diagonal approach in the vestibule.
        return (self.scene.walker == 'reactive' and robot_x is not None
                and self.leg == 1 and self.xy == self.path[1]
                and any(swept_gap(robot_x, robot_x, a, b) < .05
                        for a, b in zip(self.path[1:], self.path[2:])))

    def step(self, t, dt, robot_x):
        """Yield linear pieces (time offset, duration, start, end) for the sweep."""
        offset = 0.
        while offset < dt - EPS:
            if self.must_wait(robot_x):
                self.wait_s += dt - offset
                self.velocity = (0., 0.)
                yield offset, dt - offset, self.xy, self.xy
                return
            dest = self.path[self.leg + 1]
            remaining = dist(self.xy, dest) / self.scene.speed
            duration = min(dt - offset, remaining)
            self.velocity = tuple((b - a) / remaining for a, b in zip(self.xy, dest))
            start = self.xy
            if remaining <= duration + EPS:
                self.xy = dest
                self.leg += 1
            else:
                self.xy = tuple(a + v * duration for a, v in zip(start, self.velocity))
            yield offset, duration, start, self.xy
            offset += duration
            if self.leg == len(self.path) - 1:
                self.passed_s = t + offset
                return


@dataclass
class Occupancy:
    entered_s: Optional[float] = None
    cleared_s: Optional[float] = None
    occupied_s: float = 0.
    stationary_s: float = 0.
    blocked_s: float = 0.
    width_cost_s: float = 0.

    def update(self, gate, t, dt, x, end_x, traffic):
        """Clip one monotone linear control interval at nose and tail events."""
        if end_x == x:
            if not gate.occupied(x):
                return
            duration = dt
            self.stationary_s += dt
        else:
            speed = (end_x - x) / dt
            if x <= gate.entry < end_x:
                self.entered_s = t + (gate.entry - x) / speed
            if x < gate.clear <= end_x:
                self.cleared_s = t + (gate.clear - x) / speed
            duration = max(0., min(end_x, gate.clear) - max(x, gate.entry)) / speed
        self.occupied_s += duration
        if gate.free_width() < REQUIRED_WIDTH:
            self.blocked_s += duration
            self.width_cost_s += traffic * duration * (1 - gate.free_width() / REQUIRED_WIDTH)


def simulate(scene, policy, clock=Clock(), options=Options(), trace=None):
    """A None policy physically removes the car. No counterfactual enters command()."""
    if policy not in (*POLICIES, None) or (policy is None and scene.walker != 'reactive'):
        raise ValueError('Only reactive trials have no-car controls')
    gate = Passage(scene.width)
    clock.ticks(scene.departure_s)
    walker = Walker(scene) if scene.walker != 'none' else None
    x = START if policy else None
    occupancy = Occupancy()
    goal_s = min_gap = None
    stopped_s = intrusion_s = yield_s = 0.
    dt = clock.dt
    pause = range(clock.ticks(clock.pause_start_s), clock.ticks(clock.pause_start_s + clock.pause_s))
    for tick in range(clock.ticks(clock.budget_s)):
        t = tick * dt
        track = walker.observe(t) if walker else None
        end_x, v, reason = x, 0., 'no_car'
        if policy:
            if tick in pause and goal_s is None:
                reason = 'pause'
            else:
                v, reason = command(policy, gate, x, track, dt, options)
            end_x = integrate((x, ROBOT_Y, 0.), v, 0., dt)[0]
            if goal_s is None:
                if not v:
                    stopped_s += dt
                    if reason == 'yield':
                        yield_s += dt
                if end_x >= GOAL - EPS:
                    goal_s = t + dt
                    end_x = GOAL
            occupancy.update(gate, t, dt, x, end_x, demand(track))

        gap = None
        if track:
            for offset, duration, a, b in walker.step(t, dt, x):
                if policy:
                    distance = swept_gap(x + v * offset, x + v * (offset + duration), a, b)
                    gap = distance if gap is None else min(gap, distance)
                    # Exposure in control intervals, split at walker turns.
                    if distance < .30:
                        intrusion_s += duration
            if gap is not None:
                min_gap = gap if min_gap is None else min(gap, min_gap)

        if trace:
            trace(dict(t_s=t, x_m=x, end_x_m=end_x, v_mps=v if policy else None, reason=reason,
                       time_to_clear_s=gate.interval(x)[1] if policy else None,
                       forecast_s=gate.cost(x, demand(track), width=options.width,
                                            clearance=options.clearance) if policy else None,
                       human_x_m=track.x if track else None, human_y_m=track.y if track else None,
                       human_vx=track.vx if track else None, human_vy=track.vy if track else None,
                       free_m=gate.free_width() if policy and gate.occupied(x) else gate.width,
                       human_end_x_m=walker.xy[0] if track else None,
                       human_end_y_m=walker.xy[1] if track else None, swept_gap_m=gap))
        x = end_x
        if (not policy or goal_s is not None) and (not walker or walker.passed_s is not None):
            break

    result = dict(elapsed_s=(tick + 1) * dt, passed_s=walker.passed_s if walker else None,
                  censored=walker.passed_s is None if walker else None,
                  walker_wait_s=walker.wait_s if scene.walker == 'reactive' else None)
    if policy:
        hit = min_gap is not None and min_gap <= EPS
        result.update(vars(occupancy), goal_s=goal_s, progress=(x - START) / (GOAL - START),
                      success=goal_s is not None and not hit, timeout=goal_s is None,
                      collision=hit, min_gap_m=min_gap, intrusion_s=intrusion_s,
                      min_free_m=gate.free_width() if occupancy.occupied_s else gate.width,
                      stopped_s=stopped_s, yield_s=yield_s)
    return result


def compare(scene, clock=Clock(), options=Options(), traces=None):
    """Replay one immutable intent, including one matched no-car run when applicable."""
    def trial(policy):
        return simulate(scene, policy, clock, options, traces[policy] if traces else None)

    baseline = trial(None) if scene.walker == 'reactive' else None
    results = {}
    for policy in POLICIES:
        row = trial(policy)
        row['delay_s'] = None
        if baseline and not (row['censored'] or baseline['censored']):
            row['delay_s'] = row['passed_s'] - baseline['passed_s']
        results[policy] = row
    return dict(no_car=baseline, policies=results)
