"""Explicit exploration control using history-conditional likelihoods, same PPO."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from rl_lab.algorithms.correlated_car_policy import CorrelatedPolicy, collect_correlated
import run_learning as base


class DeterministicView:
    """For deterministic evaluation, zero innovation history stays zero."""
    def __init__(self, policy):
        self.policy = policy

    def distribution(self, observations):
        # The fixed-noise mean controller has no noise offset on its own path.
        from torch.distributions import Normal
        return Normal(self.policy.actor(observations), self.policy.log_std.clamp(-5, 2).exp())

    def action(self, latent):
        return self.policy.action(latent)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--rho', type=float, default=.99)
    parsed, remaining = parser.parse_known_args()
    if not 0 <= parsed.rho < 1:
        raise ValueError('rho must be in [0,1)')
    root = Path(remaining[remaining.index('--output') + 1])
    root.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), base.REPO / 'lab/src/rl_lab/algorithms/correlated_car_policy.py']
    metadata = {'rho': parsed.rho, 'likelihood': 'history-conditional, previous mean differentiable',
                'sources': {str(p.relative_to(base.REPO)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    saved = root / 'exploration.json'
    if saved.exists() and json.loads(saved.read_text()) != metadata:
        raise ValueError('Exploration settings/source changed; use a new run')
    saved.write_text(json.dumps(metadata, indent=2) + '\n')
    original_evaluate = base.evaluate
    def evaluate(policy, starts, label):
        return original_evaluate(DeterministicView(policy), starts, label)
    # Explicit implementation delta; all optimizer/reward/reset code is shared.
    base.Policy = lambda: CorrelatedPolicy(parsed.rho)
    base.collect = collect_correlated
    base.evaluate = evaluate
    sys.argv = [str(Path(__file__)), *remaining]
    base.main()
    summary_path = root / 'summary.json'
    summary = json.loads(summary_path.read_text())
    summary['exploration_rho'] = parsed.rho
    summary['source_sha256'].update(metadata['sources'])
    base.json_write(summary_path, summary)
    base.json_write(root / 'manifest.json', {'complete': True, 'sha256': {p.name: base.probe.digest(p)
        for p in root.iterdir() if p.is_file() and p.name != 'manifest.json'}})


if __name__ == '__main__':
    main()
