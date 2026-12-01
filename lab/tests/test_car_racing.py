import unittest

import numpy as np

from rl_lab.envs import make_environment


class CarRacingTest(unittest.TestCase):
    def test_car_racing_adapter(self) -> None:
        environment = make_environment("car_racing")
        try:
            self.assertEqual(environment.observation_shape, (4, 84, 84))
            self.assertEqual(environment.action_size, 3)
            self.assertTrue(environment.continuous)

            observation = environment.reset(seed=0)
            next_observation, reward, done = environment.step([2.0, 2.0, -1.0])
            self.assertEqual(observation.shape, (4, 84, 84))
            self.assertEqual(next_observation.shape, (4, 84, 84))
            self.assertEqual(observation.dtype, np.float32)
            self.assertEqual(next_observation.dtype, np.float32)
            self.assertGreaterEqual(float(observation.min()), -1.0)
            self.assertLessEqual(float(observation.max()), 1.0)
            self.assertIsInstance(reward, float)
            self.assertIsInstance(done, bool)
        finally:
            environment.close()


if __name__ == "__main__":
    unittest.main()
