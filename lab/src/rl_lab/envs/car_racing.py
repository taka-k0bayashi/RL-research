from collections import deque

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from PIL import Image


class CarRacingEnvironment:
    """CarRacing adapter with the observation format used by the pixel CNNs."""

    continuous = True

    def __init__(self) -> None:
        self._environment = gym.make("CarRacing-v3", continuous=True)
        observation_space = self._environment.observation_space
        action_space = self._environment.action_space
        if (
            not isinstance(observation_space, gym.spaces.Box)
            or observation_space.shape != (96, 96, 3)
        ):
            self._environment.close()
            raise TypeError("CarRacing requires a 96 x 96 RGB observation space")
        if not isinstance(action_space, gym.spaces.Box) or action_space.shape != (3,):
            self._environment.close()
            raise TypeError("CarRacing requires a three-dimensional Box action space")

        self._low = np.asarray(action_space.low, dtype=np.float32)
        self._high = np.asarray(action_space.high, dtype=np.float32)
        self._frames: deque[NDArray[np.float32]] = deque(maxlen=4)
        self.observation_shape = (4, 84, 84)
        self.action_size = 3

    @staticmethod
    def _preprocess(observation: object) -> NDArray[np.float32]:
        image = Image.fromarray(np.asarray(observation, dtype=np.uint8))
        return np.asarray(
            image.convert("L").resize((84, 84), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    def _observation(self) -> NDArray[np.float32]:
        frames = np.stack(self._frames)
        differences = frames[1:] - frames[:-1]
        return np.concatenate((frames[-1:], differences))

    def reset(self, seed: int) -> NDArray[np.float32]:
        observation, _ = self._environment.reset(seed=seed)
        frame = self._preprocess(observation)
        self._frames.extend(frame.copy() for _ in range(4))
        return self._observation()

    def step(self, action: list[float]) -> tuple[NDArray[np.float32], float, bool]:
        clipped_action = np.clip(
            np.asarray(action, dtype=np.float32), self._low, self._high
        )
        observation, reward, terminated, truncated, _ = self._environment.step(
            clipped_action
        )
        self._frames.append(self._preprocess(observation))
        return (
            self._observation(),
            float(reward),
            terminated or truncated,
        )

    def close(self) -> None:
        self._environment.close()
