"""Bounded common-rule trajectory controls; calibration frozen before all jobs."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    output = Path('runs/car-racing-curve-trajectory-controls')
    output.mkdir(parents=True, exist_ok=True)
    reference = Path('runs/car-racing-curve-controls-100k/ppo_G_seed0/episodes.csv')
    with reference.open(newline='') as file:
        rows = [r for r in csv.DictReader(file) if r['budget_cutoff'] != 'True']
    boundaries = np.quantile([float(r['mean_speed']) for r in rows], [1/3, 2/3]).tolist()
    assert boundaries[0] < boundaries[1]
    calibration = {'source': str(reference), 'sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
                   'boundaries': boundaries, 'conditioning': 'same S0 for all LOO controls; R2 adds speed bins, R3 uses K7'}
    (output / 'calibration.json').write_text(json.dumps(calibration, indent=2) + '\n')
    script = Path(__file__).resolve().with_name('run_learning.py')
    def run(method):
        root = output / method
        command = [sys.executable, '-u', str(script), '--output', str(root), '--learner', 'trajectory',
                   '--method', method, '--steps', '16384', '--boundaries', *map(str, boundaries)]
        with (output / f'{method}.stdout.log').open('w') as out, (output / f'{method}.stderr.log').open('w') as err:
            subprocess.run(command, stdout=out, stderr=err, check=True)
        summary = json.loads((root / 'summary.json').read_text())
        assert summary['complete'] and summary['device'] == 'cuda:0' and summary['steps'] == 16384
        assert summary['actor_change_L2_this_execution'] > 0
        print(f'Completed trajectory {method}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, ('G', 'R0', 'R1', 'R2', 'R3')))
    (output / 'completion.json').write_text(json.dumps({'complete': True, 'jobs': 5, 'steps_per_job': 16384,
        'seed': 0, 'device': 'cuda:0', 'scope': 'Short common-rule controls, not a validated skill-improvement comparison'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
