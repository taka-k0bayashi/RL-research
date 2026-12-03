"""Fixed-track CarRacing with separate research rewards and numeric state."""
from dataclasses import dataclass

import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing, FPS, TRACK_WIDTH


@dataclass(frozen=True)
class Reward:
    objective: float
    auxiliary: float
    exclusion: float


@dataclass(frozen=True)
class StepResult:
    observation: np.ndarray
    reward: Reward
    progress: float
    speed: float
    terminated: bool
    truncated: bool
    center_deviation: float
    stationary: bool


class _PhysicsCarRacing(CarRacing):
    def _render(self, mode):
        if mode == "state_pixels":
            return None
        return super()._render(mode)


class CarRacingStateEnvironment:
    observation_shape = (16,)
    action_size = 3
    continuous = True

    def __init__(self, track_seed=42, horizon=512, sigma=2.0,
                 stationary_threshold=0.5, render_mode=None):
        if horizon < 1 or sigma <= 0 or stationary_threshold < 0:
            raise ValueError("Invalid horizon, sigma or stationary threshold")
        self.track_seed = track_seed
        self.horizon = horizon
        self.sigma = sigma
        self.stationary_threshold = stationary_threshold
        self.environment = _PhysicsCarRacing(
            continuous=True, domain_randomize=False, render_mode=render_mode
        )
        self.steps = 0
        self.done = True

    def reset(self, seed=None):
        # Policy seeds never change the course or starting state.
        self.environment.reset(seed=self.track_seed)
        self.points = np.asarray([p[2:4] for p in self.environment.track])
        self.edges = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.edges, axis=1)
        self.arc = np.r_[0.0, np.cumsum(self.lengths)]
        self.track_length = float(self.arc[-1])
        self.steps = 0
        self.done = False
        self.position_on_track, _, _ = self.project(self.environment.car.hull.position)
        self.progress = 0.0
        return self.observation()

    def project(self, position):
        position = np.asarray(position)
        ratios = np.clip(np.sum((position - self.points) * self.edges, axis=1)
                         / self.lengths**2, 0, 1)
        projections = self.points + ratios[:, None] * self.edges
        index = int(np.argmin(np.sum((position - projections)**2, axis=1)))
        tangent = self.edges[index] / self.lengths[index]
        offset = position - projections[index]
        distance = float(np.linalg.norm(offset))
        cross = tangent[0] * offset[1] - tangent[1] * offset[0]
        signed_distance = float(np.copysign(distance, cross))
        return float(self.arc[index] + ratios[index] * self.lengths[index]), signed_distance, tangent

    def observation(self):
        hull = self.environment.car.hull
        position = np.asarray(hull.position)
        forward = np.asarray(hull.GetWorldVector((0, 1)))
        left = np.asarray(hull.GetWorldVector((-1, 0)))
        velocity = np.asarray(hull.linearVelocity)
        s, distance, tangent = self.project(position)
        targets = (s + np.asarray([5., 10., 20., 30., 40.])) % self.track_length
        indices = np.searchsorted(self.arc, targets, side="right") - 1
        ratios = (targets - self.arc[indices]) / self.lengths[indices]
        offsets = self.points[indices] + ratios[:, None] * self.edges[indices] - position
        # Fixed physical scaling, identical for every method; no running statistics.
        return np.asarray([
            velocity @ forward / 50, velocity @ left / 50,
            hull.angularVelocity / 5, distance / TRACK_WIDTH,
            tangent @ left, tangent @ forward,
            *np.column_stack((offsets @ forward / 40, offsets @ left / 40)).ravel(),
        ], dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("reset() is required before step()")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Expected three finite action values")
        self.environment.step(np.clip(action, [-1, 0, 0], [1, 1, 1]))
        hull = self.environment.car.hull
        s, distance, _ = self.project(hull.position)
        delta = (s - self.position_on_track + self.track_length / 2) % self.track_length - self.track_length / 2
        self.position_on_track = s
        self.progress += delta
        self.steps += 1
        # Test actual road polygons, not wheel contacts or the decorative border.
        failure = not any(f.TestPoint(hull.position)
                          for tile in self.environment.road for f in tile.fixtures)
        terminated = bool(failure)
        truncated = self.steps >= self.horizon and not terminated
        self.done = terminated or truncated
        speed = float(delta * FPS)
        return StepResult(
            self.observation(),
            Reward(float(delta / self.track_length),
                   float(np.exp(-distance**2 / (2 * self.sigma**2))), float(failure)),
            float(delta), speed, terminated, truncated, abs(distance),
            float(np.linalg.norm(hull.linearVelocity)) < self.stationary_threshold,
        )

    def render(self):
        return self.environment.render()

    def close(self):
        self.environment.close()
