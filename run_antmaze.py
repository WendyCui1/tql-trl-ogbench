"""Run the paired distributional PAC-FQL and TRL benchmark on OGBench AntMaze Giant."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV_NAME = 'antmaze-giant-navigate-v0'
CHECKPOINTS = (100_000, 200_000, 400_000)
METHODS = ('pac', 'trl')


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def read_scores(output, methods, seeds, steps):
    scores = {}
    for method in methods:
        for seed in seeds:
            path = output / method / f'seed-{seed}' / 'eval.csv'
            if not path.is_file():
                continue
            with path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    step = int(row['step'])
                    if step in steps:
                        scores[(method, seed, step, row['goal'])] = float(row['success_rate'])
    return scores


def score_stats(values):
    stderr = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else ''
    return len(values), statistics.mean(values), stderr


def write_summary(output, scores):
    groups = defaultdict(list)
    deltas = defaultdict(list)
    for (method, seed, step, goal), rate in sorted(scores.items()):
        groups[method, step, goal].append(100 * rate)
        if method == 'pac' and ('trl', seed, step, goal) in scores:
            deltas[step, goal].append(100 * (rate - scores['trl', seed, step, goal]))
    write_csv(
        output / 'summary.csv',
        ('method', 'step', 'goal', 'n_seeds', 'mean_success_pct', 'stderr_pct'),
        [(*key, *score_stats(values)) for key, values in sorted(groups.items())],
    )
    write_csv(
        output / 'paired_delta.csv',
        ('step', 'goal', 'n_pairs', 'pac_minus_trl_pct_points', 'stderr_pct_points'),
        [(*key, *score_stats(values)) for key, values in sorted(deltas.items())],
    )
    for (method, step, goal), values in sorted(groups.items()):
        if goal == 'overall':
            n, mean, stderr = score_stats(values)
            error = f' ± {stderr:.2f}' if n > 1 else ''
            print(f'{method}  {step:>7,}  {mean:6.2f}{error}%  (n={n})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('both', *METHODS), default='both')
    parser.add_argument('--seeds', nargs='+', type=int, default=(0,), help='Training seeds (default: 0).')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset-dir', type=Path, help='Directory containing the official train and val NPZ files.')
    parser.add_argument('--eval-episodes', type=int, default=15, help='Episodes per goal at each checkpoint.')
    parser.add_argument('--batch-size', type=int, help='Optional shared override for both algorithms.')
    parser.add_argument('--smoke', action='store_true', help='Three tiny updates and short simulator rollouts.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be nonnegative and unique.')
    if args.eval_episodes < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Episode count and batch size must be positive.')
    if args.smoke and args.batch_size is not None:
        parser.error('Smoke mode uses its own small batch size.')

    methods = METHODS if args.method == 'both' else (args.method,)
    seeds = (0,) if args.smoke else args.seeds
    steps = (1, 2, 3) if args.smoke else CHECKPOINTS
    run_name = 'pac-vs-trl-smoke' if args.smoke else f'{ENV_NAME}-pac-vs-trl'
    output = (args.output or ROOT / 'exp' / run_name).expanduser().resolve()
    dataset_path = None
    if args.dataset_dir is not None:
        dataset_path = args.dataset_dir.expanduser().resolve() / f'{ENV_NAME}.npz'
        validation_path = dataset_path.with_name(f'{ENV_NAME}-val.npz')
        if not (args.dry_run or args.summary_only) and not all(
            path.is_file() for path in (dataset_path, validation_path)
        ):
            parser.error(f'Expected {dataset_path} and {validation_path}.')

    if not args.summary_only:
        for method in methods:
            for seed in seeds:
                run = output / method / f'seed-{seed}'
                command = [
                    sys.executable, '-u', str(ROOT / 'train_antmaze.py'),
                    '--method', method, '--seed', str(seed), '--output', str(run),
                    '--eval-episodes', str(args.eval_episodes),
                ]
                if dataset_path is not None:
                    command += ['--dataset-path', str(dataset_path)]
                if args.batch_size is not None:
                    command += ['--batch-size', str(args.batch_size)]
                if args.smoke:
                    command.append('--smoke')
                print(shlex.join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=ROOT, check=True)
    if args.dry_run:
        return 0

    scores = read_scores(output, methods, seeds, steps)
    if not scores:
        print(f'No evaluation rows in {output}', file=sys.stderr)
        return 1
    if args.summary_only or args.method == 'both':
        write_summary(output, scores)
        print(f'CSV reports: {output}')
    missing = [
        f'{method}/seed-{seed}@{step}'
        for method in methods for seed in seeds for step in steps
        if (method, seed, step, 'overall') not in scores
    ]
    if missing:
        print('Missing evaluations: ' + ', '.join(missing), file=sys.stderr)
    return int(bool(missing))


if __name__ == '__main__':
    raise SystemExit(main())
