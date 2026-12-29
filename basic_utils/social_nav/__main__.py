"""Run a small deterministic passage matrix and save auditable local traces."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .passage import Options, POLICIES
from .simulation import Clock, Scene, compare


def matrix(speed):
    for name, width in (('door', .90), ('wide', 2.10)):
        yield f'{name}_empty', Scene(width, 'none')
        for walker in ('fixed', 'reactive'):
            for departure in (0, 30):
                yield f'{name}_{walker}_{departure}', Scene(width, walker, departure, speed)


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(directory, clock, options, speed):
    cases = dict(matrix(speed))
    for scene in cases.values():
        clock.ticks(scene.departure_s)
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    report = dict(version='p0', head=head, python=sys.version.split()[0], seed=None,
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(source.glob('*.py'))},
                  clock=asdict(clock), options=asdict(options), trials={})
    rows = []
    for name, scene in cases.items():
        traces = {key: [] for key in (*POLICIES, None)}
        result = compare(scene, clock, options, {k: v.append for k, v in traces.items()})
        report['trials'][name] = dict(scene=asdict(scene), **result)
        for policy, values in result['policies'].items():
            rows.append(dict(case=name, policy=policy, **values))
        for key, trace in traces.items():
            if trace:
                write_csv(directory / f'{name}_{key or "no_car"}.csv', trace)
    write_csv(directory / 'metrics.csv', rows)
    (directory / 'report.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory, e.g. outputs/p0')
    parser.add_argument('--dt', type=float, default=.05, help='Simulation seconds per tick')
    parser.add_argument('--budget', type=float, default=90., help='Seconds per trial')
    parser.add_argument('--speed', type=float, default=.5, help='Walker speed in m/s')
    parser.add_argument('--pause-start', type=float, default=0., help='Start of a replayed robot pause')
    parser.add_argument('--pause', type=float, default=0., help='Robot pause duration in seconds')
    parser.add_argument('--no-width', action='store_true', help='Assume full blockage in the forecast')
    parser.add_argument('--no-clearance', action='store_true', help='Cap forecast occupancy at 2 s')
    parser.add_argument('--no-yield', action='store_true', help='Disable outside waiting')
    parser.add_argument('--no-prediction', action='store_true', help='Disable 2 s constant-velocity checks')
    args = parser.parse_args()
    options = Options(width=not args.no_width, clearance=not args.no_clearance,
                      yield_outside=not args.no_yield, prediction=not args.no_prediction)
    try:
        clock = Clock(args.dt, args.budget, args.pause_start, args.pause)
        run(args.output, clock, options, args.speed)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(args.output / 'metrics.csv')


if __name__ == '__main__':
    main()
