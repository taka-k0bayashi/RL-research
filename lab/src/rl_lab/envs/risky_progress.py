"""Exactly enumerable one-step progress/failure model; no physics or NN.

The independent exponential-family policy has two parameters: speed and skill
tilts. These coordinates make score directions interpretable, but are not a
claim about other parameterizations or coupled policies.
"""
from dataclasses import dataclass

import numpy as np


def failure_probability(speed, skill):
    speed, skill = np.broadcast_arrays(np.asarray(speed, float), np.asarray(skill, float))
    if (not np.isfinite(speed).all() or not np.isfinite(skill).all()
            or np.any((speed < 0) | (speed > 1)) or np.any(np.abs(skill) > 1)):
        raise ValueError("Require finite speed in [0,1] and skill in [-1,1]")
    return speed * (0.02 + 0.98 * ((skill - 1) / 2) ** 2)


def softmax(values):
    weights = np.exp(values - np.max(values))
    return weights / weights.sum()


@dataclass(frozen=True)
class IndependentPolicy:
    speed_tilt: float = 0.
    skill_tilt: float = 0.

    def __post_init__(self):
        if not np.isfinite([self.speed_tilt, self.skill_tilt]).all():
            raise ValueError("Policy parameters must be finite")

    @property
    def speeds(self):
        return np.linspace(0., 1., 5)

    @property
    def skills(self):
        return np.linspace(-1., 1., 5)

    @property
    def probabilities(self):
        # Deliberately favor unskilled control without making it deterministic.
        return (softmax(self.speed_tilt * self.speeds),
                softmax(np.log([.01, .04, .90, .04, .01]) + self.skill_tilt * self.skills))

    def scores(self, speeds, skills):
        pv, pu = self.probabilities
        return np.stack((speeds - pv @ self.speeds, skills - pu @ self.skills), axis=-1)

    def enumerate(self):
        pv, pu = self.probabilities
        v, u, f = np.meshgrid(self.speeds, self.skills, [0., 1.], indexing='ij')
        probability_f = failure_probability(v, u)
        weights = pv[:, None, None] * pu[None, :, None] * np.where(f == 1, probability_f, 1 - probability_f)
        return v.ravel(), u.ravel(), f.ravel(), weights.ravel()

    def evaluate(self, penalty=5.):
        v, _, f, weights = self.enumerate()
        return {"progress": float(weights @ v), "failure_rate": float(weights @ f),
                "expected_reward": float(weights @ (v - penalty * f))}

    def exact_gradients(self, penalty=5.):
        v, u, f, weights = self.enumerate()
        z = self.scores(v, u)
        _, pu = self.probabilities
        conditional_f = v * (pu @ failure_probability(1., self.skills))
        def expectation(signal):
            return (weights[:, None] * signal[:, None] * z).sum(axis=0)
        objective = expectation(v)
        failure = expectation(-f)
        conditional = expectation(conditional_f - f)
        return {"objective": objective, "failure_raw": failure,
                "failure_conditional": conditional,
                "total_raw": objective + penalty * failure,
                "total_unconditional": objective + penalty * failure,
                "total_conditional": objective + penalty * conditional}

    def sample(self, rng, batches, episodes):
        if batches < 1 or episodes < 2:
            raise ValueError("Require positive batches and at least two episodes")
        pv, pu = self.probabilities
        shape = (batches, episodes)
        v = rng.choice(self.speeds, size=shape, p=pv)
        u = rng.choice(self.skills, size=shape, p=pu)
        f = (rng.random(shape) < failure_probability(v, u)).astype(float)
        return v, u, f


def loo(values):
    values = np.asarray(values, float)
    if values.shape[-1] < 2:
        raise ValueError("Leave-one-out requires at least two samples")
    return (values.sum(axis=-1, keepdims=True) - values) / (values.shape[-1] - 1)


def sampled_gradients(policy, v, u, f, penalty=5., neighbors=7, offset=0.):
    """Same independent batches for all estimators; own sample always excluded.

    R2 conditions on exact speed values. Singleton signals are zero, hence can
    attenuate the skill gradient in finite batches. R3 may cross speed values.
    The constant offset is a separate variance control, not an auxiliary reward.
    """
    if v.ndim != 2 or v.shape != u.shape or v.shape != f.shape or v.shape[1] < 2:
        raise ValueError("Expected equal [batches, episodes] arrays, episodes >= 2")
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    z = policy.scores(v, u)
    adv_g = v - loo(v)
    signals = {"R0": adv_g - penalty * f + offset,
               "R1": adv_g - penalty * (f - loo(f))}
    _, pu = policy.probabilities
    signals['oracle'] = adv_g + penalty * (v * (pu @ failure_probability(1., policy.skills)) - f)
    same = v[:, :, None] == v[:, None, :]
    indices = np.arange(v.shape[1])
    same[:, indices, indices] = False
    counts = same.sum(axis=-1)
    means = np.divide((same * f[:, None, :]).sum(-1), counts,
                      out=np.zeros_like(f), where=counts > 0)
    signals['R2'] = adv_g + penalty * np.where(counts > 0, means - f, 0.)
    distances = np.abs(v[:, :, None] - v[:, None, :])
    distances[:, indices, indices] = np.inf
    order = np.argsort(distances, axis=-1, kind='stable')[:, :, :min(neighbors, v.shape[1] - 1)]
    near_f = np.take_along_axis(np.broadcast_to(f[:, None, :], distances.shape), order, axis=2).mean(-1)
    signals['R3'] = adv_g + penalty * (near_f - f)
    gradients = {name: (signal[:, :, None] * z).mean(axis=1) for name, signal in signals.items()}
    details = {"singleton_fraction": float(np.mean(counts == 0)),
               "knn_distance_mean": float(np.take_along_axis(distances, order, axis=2).mean())}
    return gradients, details
