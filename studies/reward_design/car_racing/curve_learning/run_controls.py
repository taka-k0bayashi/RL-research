"""Execute a bounded, matched curve-learning comparison and verify its evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--trajectory', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.steps < 1:
        parser.error('Invalid concurrency or step budget')
    script = Path(__file__).resolve().with_name('run_learning.py')
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.trajectory:
        jobs = [('trajectory', method, seed) for method in ('G', 'R0', 'R1', 'R2', 'R3') for seed in args.seeds]
    else:
        jobs = [('ppo', method, seed) for method in ('G', 'F') for seed in args.seeds]
    def execute(job):
        learner, method, seed = job
        root = args.output / f'{learner}_{method}_seed{seed}'
        command = [sys.executable, '-u', str(script), '--output', str(root), '--steps', str(args.steps),
                   '--learner', learner, '--method', method, '--seed', str(seed)]
        if (root / 'checkpoint.pt').exists():
            command.append('--resume')
        with (args.output / f'{learner}_{method}_seed{seed}.stdout.log').open('w', encoding='utf-8') as out, \
             (args.output / f'{learner}_{method}_seed{seed}.stderr.log').open('w', encoding='utf-8') as err:
            subprocess.run(command, stdout=out, stderr=err, check=True)
        summary = json.loads((root / 'summary.json').read_text())
        if (summary['device'] != 'cuda:0' or summary['steps'] != args.steps or not summary['complete']
                or summary['actor_change_L2_this_execution'] <= 0):
            raise ValueError(f'Invalid completed job: {root}')
        manifest = json.loads((root / 'manifest.json').read_text())
        for name, expected in manifest['sha256'].items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Artifact mismatch: {root / name}')
        for name, expected in summary['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Source mismatch: {name}')
        print(f'Completed {learner}/{method} seed={seed}: {[r["progress"] for r in summary["final"]]}', flush=True)
        return root, summary
    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute, job) for job in jobs]
        for future in as_completed(futures):
            completed.append(future.result())
    rows = []
    for root, summary in sorted(completed):
        for result in summary['final']:
            rows.append({'learner': summary['protocol']['learner'], 'method': summary['protocol']['method'],
                         'seed': summary['protocol']['seed'], 'steps': summary['steps'],
                         'start': result['start'], 'progress': result['progress'], 'failure': result['failure'],
                         'stationary_rate': result['stationary_rate'], 'center_deviation': result['center_deviation'],
                         'training_failures': summary['training_failures']})
    with (args.output / 'comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {'complete': True, 'jobs': len(completed), 'steps_per_job': args.steps,
              'device': 'cuda:0', 'seeds': args.seeds, 'trajectory': args.trajectory,
              'summaries': [str(root / 'summary.json') for root, _ in completed]}
    (args.output / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
