import unittest
from dataclasses import replace

import numpy as np

from rl_lab.envs import make_environment
from rl_lab.envs.box2d_locomotion import Box2DLocomotionEnvironment
from rl_lab.envs.robots2d import make_g1

A2_JOINTS = tuple(
    f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("thigh", "calf")
)
G1_JOINTS = (
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_joint",
)


class Locomotion2DTest(unittest.TestCase):
    def test_spaces_and_joints(self) -> None:
        for name, joints, observation_size, mass in (
            # Official model masses: A2 URDF, G1 29-DoF MJCF.
            ("a2_2d", A2_JOINTS, 30, 40.071),
            ("g1_2d", G1_JOINTS, 41, 35.112),
        ):
            with self.subTest(environment=name):
                environment = make_environment(name)
                try:
                    self.assertTrue(environment.continuous)
                    self.assertEqual(environment.joint_names, joints)
                    self.assertEqual(environment.action_size, len(joints))
                    self.assertEqual(environment.observation_shape, (observation_size,))
                    self.assertAlmostEqual(environment.total_mass, mass, places=2)
                    observation = environment.reset(seed=0)
                    self.assertEqual(observation.shape, (observation_size,))
                    self.assertEqual(observation.dtype, np.float32)
                    box2d_mass = sum(body.mass for body in environment._bodies.values())
                    self.assertAlmostEqual(box2d_mass, mass, places=2)
                    next_observation, reward, done = environment.step(
                        np.zeros(environment.action_size)
                    )
                    self.assertEqual(next_observation.shape, (observation_size,))
                    self.assertIsInstance(reward, float)
                    self.assertIsInstance(done, bool)
                finally:
                    environment.close()

    def test_unitree_joint_convention(self) -> None:
        # A2 default pose (thigh 0.8, calf -1.5): knee behind the hip, foot ahead of the knee.
        environment = make_environment("a2_2d", {"initial_joint_noise": 0.0})
        try:
            environment.reset(seed=0)
            positions, _ = environment.joint_state()
            np.testing.assert_allclose(positions, environment.default_joint_positions, atol=1e-6)
            hip = environment.link_position("FL_thigh")
            knee = environment.link_position("FL_calf")
            foot = environment.link_position("FL_calf", (0.0, -0.275))
            self.assertLess(knee[0], hip[0])
            self.assertGreater(foot[0], knee[0])
        finally:
            environment.close()

        # G1 default pose (knee 0.3): the ankle is behind the knee, the sole is flat.
        environment = make_environment("g1_2d", {"initial_joint_noise": 0.0})
        try:
            environment.reset(seed=0)
            knee = environment.link_position("left_shin")
            ankle = environment.link_position("left_foot")
            self.assertLess(ankle[0], knee[0])
            self.assertAlmostEqual(environment._bodies["left_foot"].angle, 0.0, places=6)
        finally:
            environment.close()

    def _stand(self, environment: Box2DLocomotionEnvironment) -> None:
        try:
            environment.reset(seed=0)
            base = environment.robot.links[0].name
            start = environment.link_position(base)
            settled = start
            for step in range(100):  # 2 seconds.
                _, _, done = environment.step(np.zeros(environment.action_size))
                self.assertFalse(done)
                if step == 49:
                    settled = environment.link_position(base)
            end = environment.link_position(base)
            # PD sag under body weight settles within the first second.
            self.assertLess(abs(settled[1] - start[1]), 0.1)
            np.testing.assert_allclose(end, settled, atol=0.005)
            # The soles rest on z = 0 despite Box2D's contact skin.
            for link in environment._feet:
                sole = environment.sole_position(link.name)
                self.assertLess(abs(sole[1]), 0.008)
        finally:
            environment.close()

    def test_a2_stands_on_pd(self) -> None:
        self._stand(make_environment("a2_2d"))

    def test_g1_stands_when_joints_are_locked(self) -> None:
        # With unitree_rl_gym gains (ankle kp=40) G1 tips forward without a
        # policy, as in MuJoCo, so check contact and mass data on a rigid G1.
        robot = make_g1()
        links = tuple(
            replace(
                link,
                joint=replace(
                    link.joint,
                    lower=link.joint.default - 1e-4,
                    upper=link.joint.default + 1e-4,
                    kp=0.0,
                    kd=0.0,
                ),
            )
            if link.joint is not None
            else link
            for link in robot.links
        )
        self._stand(
            Box2DLocomotionEnvironment(
                replace(robot, links=links), {"initial_joint_noise": 0.0}
            )
        )

    def test_positive_target_increases_joint_angle(self) -> None:
        environment = make_environment("g1_2d", {"initial_joint_noise": 0.0})
        try:
            environment.reset(seed=0)
            action = np.zeros(environment.action_size)
            elbow = environment.joint_names.index("left_elbow_joint")
            action[elbow] = 2.0  # +0.5 rad target offset.
            for _ in range(25):
                environment.step(action)
            positions, _ = environment.joint_state()
            self.assertGreater(
                positions[elbow] - environment.default_joint_positions[elbow], 0.3
            )
        finally:
            environment.close()

    def test_options(self) -> None:
        with self.assertRaises(ValueError):
            make_environment("a2_2d", {"unknown": 1})
        with self.assertRaises(ValueError):
            make_environment("a2_2d", {"reward_weights": {"unknown": 1.0}})
        with self.assertRaises(ValueError):
            make_environment("cartpole", {"reward_weights": {}})

        defaults = make_environment("a2_2d")
        weights = {name: 0.0 for name in defaults.robot.reward_weights} | {"alive": 2.0}
        defaults.close()
        environment = make_environment(
            "a2_2d",
            {
                "reward_weights": weights,
                "command_range": [1.0, 1.0],
                "episode_seconds": 0.2,
            },
        )
        try:
            environment.reset(seed=0)
            self.assertEqual(environment.command, 1.0)
            rewards = []
            done = False
            while not done:
                _, reward, done = environment.step(np.zeros(environment.action_size))
                rewards.append(reward)
            self.assertEqual(len(rewards), 10)
            np.testing.assert_allclose(rewards, 2.0 * environment.control_dt)
            self.assertAlmostEqual(environment.episode_reward_terms["alive"], 0.4)
        finally:
            environment.close()

    def test_reset_is_deterministic(self) -> None:
        environment = make_environment("g1_2d")
        try:
            trajectories = []
            for _ in range(2):
                observations = [environment.reset(seed=3)]
                for _ in range(20):
                    observations.append(environment.step(np.full(environment.action_size, 0.3))[0])
                trajectories.append(np.stack(observations))
            np.testing.assert_array_equal(trajectories[0], trajectories[1])
        finally:
            environment.close()


if __name__ == "__main__":
    unittest.main()
