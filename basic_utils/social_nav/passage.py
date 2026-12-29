"""Straight passage in metres. The robot travels along +x, pedestrians along -x."""
from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from typing import Optional


# Stock envelope, not a mounted robot or its enlarged planning footprint.
HALF_LENGTH = .21375
HALF_WIDTH = .208
V_MAX = .03
W_MAX = .1
PERSON_RADIUS = .20
REQUIRED_WIDTH = 2 * PERSON_RADIUS + .10
ROBOT_Y = -.18
START = -.60
HOLD = -.45
GOAL = 1.20
EPS = 1e-10


def integrate(pose, v, omega, dt):
    """Constant twist at the body centre, without acceleration or reverse."""
    x, y, yaw = pose
    if dt <= 0 or not all(map(isfinite, (*pose, v, omega, dt))):
        raise ValueError('Expected finite inputs and positive dt')
    v = min(V_MAX, max(0., v))
    omega = min(W_MAX, max(-W_MAX, omega))
    half = omega * dt / 2
    distance = v * dt * (sin(half) / half if half else 1.)
    return x + distance * cos(yaw + half), y + distance * sin(yaw + half), yaw + 2 * half


@dataclass(frozen=True)
class Passage:
    width: float
    length: float = .60

    def __post_init__(self):
        if not (isfinite(self.width) and self.width > 2 * (abs(ROBOT_Y) + HALF_WIDTH)
                and isfinite(self.length) and 0 < self.length < GOAL - HALF_LENGTH):
            raise ValueError('The straight route must fit and clear the passage')

    @property
    def entry(self):
        return -HALF_LENGTH

    @property
    def clear(self):
        return self.length + HALF_LENGTH

    def occupied(self, x):
        return self.entry < x < self.clear

    def free_width(self, y=ROBOT_Y):
        """Widest connected side gap with the robot inside, not the sum of two gaps."""
        if abs(y) + HALF_WIDTH > self.width / 2:
            raise ValueError('Footprint outside passage')
        return self.width / 2 + abs(y) - HALF_WIDTH

    def interval(self, x, speed=V_MAX, dwell_s=0.):
        """Time from now to nose entry and tail exit. Dwell is inside the gate."""
        if not (isfinite(x) and 0 < speed <= V_MAX and isfinite(dwell_s) and dwell_s >= 0):
            raise ValueError('Invalid speed or dwell')
        if x >= self.clear:
            return 0., 0.
        return max(0., self.entry - x) / speed, (self.clear - x) / speed + dwell_s

    def cost(self, x, demand, *, dwell_s=0., width=True, clearance=True):
        """Demand-weighted width deficit integrated over the projected occupancy (s).

        P0 uses a constant demand over the interval. This proxy is not human delay.
        """
        if not 0 <= demand <= 1:
            raise ValueError('Demand must be a probability')
        enter, leave = self.interval(x, dwell_s=dwell_s)
        deficit = max(0., 1 - self.free_width() / REQUIRED_WIDTH) if width else 1.
        duration = leave - enter if clearance else min(2., leave - enter)
        return demand * deficit * duration


@dataclass(frozen=True)
class Track:
    x: float
    y: float
    vx: float
    vy: float


def demand(track):
    """Binary observed traffic, without extrapolating any individual long term."""
    return float(track is not None and track.x > HOLD and track.vx <= 0)


def swept_gap(x, end_x, start, end):
    """Exact min disk/box surface gap on one linear relative-motion segment."""
    a = (start[0] - x, start[1] - ROBOT_Y)
    b = (end[0] - end_x, end[1] - ROBOT_Y)
    dx, dy = b[0] - a[0], b[1] - a[1]
    # A closest pair includes a segment endpoint, a box vertex, or an
    # intersection. Clip against the two slabs for the intersection case.
    low, high = 0., 1.
    for p, d, h in ((a[0], dx, HALF_LENGTH), (a[1], dy, HALF_WIDTH)):
        if d:
            u, v = (-h - p) / d, (h - p) / d
            low, high = max(low, min(u, v)), min(high, max(u, v))
        elif abs(p) > h:
            high = -1.
    if low <= high:
        return -PERSON_RADIUS
    distance = min(hypot(max(0., abs(px) - HALF_LENGTH), max(0., abs(py) - HALF_WIDTH))
                   for px, py in (a, b))
    length2 = dx * dx + dy * dy
    if length2:
        for u in (-HALF_LENGTH, HALF_LENGTH):
            for v in (-HALF_WIDTH, HALF_WIDTH):
                t = min(1., max(0., ((u - a[0]) * dx + (v - a[1]) * dy) / length2))
                distance = min(distance, hypot(a[0] + dx * t - u, a[1] + dy * t - v))
    return distance - PERSON_RADIUS


@dataclass(frozen=True)
class Options:
    width: bool = True
    clearance: bool = True
    yield_outside: bool = True
    prediction: bool = True


POLICIES = ('stop', 'predict', 'outside')


def command(policy: str, gate: Passage, x: float, track: Optional[Track], dt: float,
            options: Options):
    """Return forward m/s and reason. Only current measurements enter this layer."""
    if policy not in POLICIES:
        raise ValueError(policy)
    if x >= GOAL - EPS:
        return 0., 'goal'
    speed = min(V_MAX, (GOAL - x) / dt)
    if track is None:
        return speed, 'drive'

    def clearance_after(seconds):
        return swept_gap(x, min(GOAL, x + speed * seconds), (track.x, track.y),
                         (track.x + track.vx * seconds, track.y + track.vy * seconds))

    # Identical last-resort brake. A fixed trajectory can still hit a stopped car.
    if clearance_after(dt) <= .02:
        return 0., 'brake'
    if policy == 'stop':
        if hypot(track.x - x, track.y - ROBOT_Y) <= 1.5:
            return 0., 'near'
    else:
        if policy == 'outside' and options.yield_outside and x <= HOLD + EPS:
            risk = gate.cost(x, demand(track), width=options.width, clearance=options.clearance)
            if risk >= 2.:
                if x >= HOLD - EPS:
                    return 0., 'yield'
                speed = min(speed, (HOLD - x) / dt)
        if options.prediction and clearance_after(2.) <= .08:
            return 0., 'predicted'
    return speed, 'drive'
