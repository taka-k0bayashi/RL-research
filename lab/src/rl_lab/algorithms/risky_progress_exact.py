"""Exact score gradients for the coupled two-parameter Risky Progress policy."""
from dataclasses import dataclass

import numpy as np

from rl_lab.envs.risky_progress import IndependentPolicy, failure_probability


@dataclass(frozen=True)
class CoupledPolicy:
    a: float = 0.
    b: float = 0.
    coupling: float = 0.
    freeze_b: bool = False

    def statistics(self):
        if self.freeze_b and self.b != 0:
            raise ValueError('Frozen b must be zero')
        if not np.isfinite([self.a, self.b, self.coupling]).all():
            raise ValueError('Parameters must be finite')
        policy = IndependentPolicy(self.a, self.b - self.coupling * self.a)
        v, u, f, weights = policy.enumerate()
        # Derivative of log pi in the actual trainable coordinates (a,b).
        independent_scores = policy.scores(v, u)
        scores = independent_scores.copy()
        scores[:, 0] -= self.coupling * independent_scores[:, 1]
        if self.freeze_b:
            scores[:, 1] = 0.
        _, pu = policy.probabilities
        reference_failure = float(pu @ failure_probability(1., policy.skills))
        def gradient(signal):
            return np.sum((weights * signal)[:, None] * scores, axis=0)
        objective = float(weights @ v)
        failure = float(weights @ f)
        return {
            'objective': objective, 'skill': 1 - reference_failure,
            'failure_rate': failure, 'reference_failure': reference_failure,
            'objective_gradient': gradient(v),
            'exclusion_gradient': gradient(-f),
            'conditional_gradient': gradient(v * reference_failure - f),
        }


def project(objective, component):
    """Remove only the component opposing the objective in Euclidean coordinates."""
    norm_squared = float(objective @ objective)
    if norm_squared == 0.:
        return component.copy(), True
    return component - min(0., float(objective @ component)) / norm_squared * objective, False


def directions(stats, penalty=5.):
    g = stats['objective_gradient']
    e = stats['exclusion_gradient']
    c = stats['conditional_gradient']
    pe, zero = project(g, e)
    pc, _ = project(g, c)
    return {'A': g, 'B': g + penalty * e, 'C': g + penalty * c,
            'D': g + penalty * pe, 'E': g + penalty * pc}, zero
