"""Exact counterexample to extending independent speed/skill conclusions."""
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_lab.envs.risky_progress import failure_probability, softmax


def main():
    speeds = np.linspace(0., 1., 5)
    skills = 1 - 2 * speeds
    failure = failure_probability(speeds, skills)
    def evaluate(theta):
        p = softmax(theta * speeds)
        return np.array([p @ speeds, p @ skills, p @ failure, p @ (speeds - 5 * failure)])
    p = np.full(5, .2)
    score = speeds - p @ speeds
    g = float(p @ (speeds * score))
    penalty_gradient = float(p @ (-failure * score))
    ordinary = g + 5 * penalty_gradient
    # Given speed, control is fixed; the expected residual score is exactly 0.
    conditional_failure = float(p @ ((failure - failure) * score))
    conditional = g + 5 * conditional_failure
    eps = 1e-5
    finite_difference = (evaluate(eps)[3] - evaluate(-eps)[3]) / (2 * eps)
    assert abs(finite_difference - ordinary) < 1e-10
    before, after = evaluate(0.), evaluate(.1 * conditional)
    assert conditional_failure == 0 and after[2] > before[2] and after[1] < before[1]
    root = Path(__file__).resolve().parent
    result = {'model': 'v in five fixed values, u=1-2v, pi(v) proportional to exp(theta*v)',
              'objective_gradient': g, 'ordinary_gradient': ordinary,
              'conditional_gradient': conditional, 'conditional_failure_gradient': conditional_failure,
              'ordinary_gradient_finite_difference': float(finite_difference),
              'before': dict(zip(('progress', 'skill', 'failure_rate', 'reward'), before.tolist())),
              'after_conditional_step': dict(zip(('progress', 'skill', 'failure_rate', 'reward'), after.tolist())),
              'interpretation': 'Correction removes every failure gradient when speed determines skill. It can increase speed while reducing skill and increasing failures. The independent-policy separation is not general.',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = root / 'data/coupled_policy.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['sha256']['data/coupled_policy.json'] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
