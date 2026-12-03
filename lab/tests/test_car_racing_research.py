import unittest
import json
import copy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import (
    Episode, Policy, collect, conditional_corrections, prepare_batch, update,
)
from rl_lab.envs.car_racing_state import CarRacingStateEnvironment
from rl_lab.algorithms.car_racing_trajectory import trajectory_advantages, update_trajectories


def episode(speed, failure, auxiliary=1., length=4):
    return Episode(
        observations=[np.zeros(16, np.float32)] * length,
        latents=[np.zeros(3, np.float32)] * length,
        log_probabilities=[0.] * length, values=[0.] * length,
        rewards=[[.01, auxiliary, 0.]] * (length-1) + [[.01, auxiliary, failure]],
        speeds=[speed] * length, deviations=[0.] * length,
        stationary=[speed == 0] * length,
    )


class StateEnvironmentTest(unittest.TestCase):
    def test_fixed_course_and_stationary_horizon(self):
        env = CarRacingStateEnvironment()
        try:
            initial = env.reset(seed=1)
            points = env.points.copy()
            for _ in range(512):
                result = env.step([0, 0, 0])
                self.assertFalse(result.terminated)
                self.assertEqual(result.reward.exclusion, 0)
            self.assertTrue(result.truncated)
            self.assertTrue(result.stationary)
            self.assertGreater(result.reward.auxiliary, .99)
            self.assertLess(abs(env.progress), .01)
            np.testing.assert_array_equal(env.reset(seed=999), initial)
            np.testing.assert_array_equal(env.points, points)
            self.assertEqual(initial.shape, (16,))
            self.assertEqual(initial.dtype, np.float32)
            env.step([0, 0, 0])
            self.assertIsNone(env.environment.state)
        finally:
            env.close()

    def test_offroad_center_is_failure(self):
        env = CarRacingStateEnvironment()
        try:
            env.reset()
            env.environment.car.hull.position = (300, 300)
            result = env.step([0, 0, 0])
            self.assertTrue(result.terminated)
            self.assertEqual(result.reward.exclusion, 1.)
            with self.assertRaises(RuntimeError):
                env.step([0, 0, 0])
        finally:
            env.close()

    def test_projection_and_signed_reverse_progress(self):
        env = CarRacingStateEnvironment()
        try:
            env.reset()
            for i in (0, 20, len(env.points)-1):
                s, _, _ = env.project(env.points[i] + .4 * env.edges[i])
                self.assertAlmostEqual(s, env.arc[i] + .4 * env.lengths[i], places=5)
            # Isolate progress calculation from Box2D to test reverse and lap seam.
            s = env.track_length - .1
            env.position_on_track = .1
            with patch.object(env.environment, "step"), patch.object(env, "project", return_value=(s, 0., np.ones(2))):
                result = env.step([0, 0, 0])
            self.assertAlmostEqual(result.progress, -.2)
            self.assertLess(result.reward.objective, 0)
        finally:
            env.close()


class PPOTest(unittest.TestCase):
    def test_two_control_mapping_entropy_and_latent_diagnostics(self):
        torch.set_num_threads(1)
        policy = Policy(2)
        actions = policy.action(torch.tensor([[0., 1.], [0., -1.], [0., 0.]]))
        self.assertTrue(torch.all(actions[:, 1] * actions[:, 2] == 0))
        self.assertEqual(actions[2].tolist(), [0., 0., 0.])
        self.assertGreater(actions[0, 1], 0)
        self.assertGreater(actions[1, 2], 0)
        env = CarRacingStateEnvironment(horizon=8)
        try:
            diagnostics = {}
            episodes, _ = collect(policy, [env], 8, diagnostics=diagnostics)
            self.assertEqual(diagnostics["gas_brake_overlap_rate"], 0)
            self.assertIn("latent_std/throttle", diagnostics)
            batch, _ = prepare_batch(episodes, "A3", 2, 5, 8, [3, 15], .95)
            loss = update(policy, torch.optim.Adam(policy.parameters(), lr=3e-4), batch,
                          epochs=1, entropy_coef=.01)
            self.assertTrue(np.isfinite(loss))
            # Bounded entropy penalizes saturation of the mean, unlike latent entropy.
            with torch.no_grad():
                policy.actor[-1].bias[1] = 8.
            policy.zero_grad()
            policy.entropy(torch.zeros(32, 16)).mean().backward()
            self.assertLess(policy.actor[-1].bias.grad[1], -1.)
        finally:
            env.close()

    def test_trajectory_conditioning_excludes_self_and_cutoffs(self):
        episodes = [episode(0, 0, 1), episode(1, 1, .5), episode(10, 1, .25)]
        eligible, advantage, diagnostics = trajectory_advantages(episodes, "R3", 2, 5, 4, [2, 8], neighbors=1)
        # Equal G cancels; nearest other episodes are 1, 0, 1.
        np.testing.assert_allclose(advantage, [6., -6., -.5])
        self.assertAlmostEqual(diagnostics["neighbor_distance_mean"], 11/3)
        _, fixed, diagnostics = trajectory_advantages(episodes, "R2", 2, 5, 4, [2, 8])
        np.testing.assert_allclose(fixed, [6., -6., 0.], atol=1e-14)
        self.assertAlmostEqual(diagnostics["singleton_fraction"], 1/3)
        episodes[1].budget_cutoff = True
        eligible, fixed, _ = trajectory_advantages(episodes, "R2", 2, 5, 4, [2, 8])
        np.testing.assert_array_equal(eligible, [0, 2])
        np.testing.assert_array_equal(fixed, 0)
        episodes[0].budget_cutoff = episodes[2].budget_cutoff = True
        eligible, fixed, _ = trajectory_advantages(episodes, "R1", 2, 5, 4, [2, 8])
        self.assertEqual(len(eligible), 0)
        from rl_lab.car_racing_research import append_rows
        policy = Policy()
        optimizer = torch.optim.Adam(policy.parameters())
        episodes[0].budget_cutoff = episodes[2].budget_cutoff = False
        diagnostics = {}
        update_trajectories(policy, optimizer, episodes, "R1", 2, 5, 4, [2, 8], diagnostics=diagnostics)
        episodes[0].budget_cutoff = episodes[2].budget_cutoff = True
        empty_diagnostics = {}
        update_trajectories(policy, optimizer, episodes, "R1", 2, 5, 4, [2, 8], diagnostics=empty_diagnostics)
        self.assertEqual(set(diagnostics), set(empty_diagnostics))
        # A final partial cohort has a different dict insertion order; CSV must
        # preserve the existing header rather than silently shifting columns.
        with TemporaryDirectory() as temporary:
            import csv
            path = Path(temporary) / "diagnostics.csv"
            append_rows(path, [{"steps": 10, **diagnostics}])
            append_rows(path, [{"steps": 12, **empty_diagnostics}])
            with path.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(float(rows[1]["eligible_episodes"]), 0.)
            self.assertEqual(float(rows[1]["cutoff_episodes"]), 3.)
            self.assertEqual(float(rows[1]["actor_grad_norm"]), 0.)

    def test_trajectory_update_matches_variable_length_gradient_without_critic(self):
        torch.set_num_threads(1)
        torch.manual_seed(54)
        policy = Policy(2)
        expected = copy.deepcopy(policy)
        episodes = [episode(0, 0, length=2), episode(1, 1, .5, length=5)]
        for index, e in enumerate(episodes):
            e.observations = [np.full(16, .1, np.float32)] * len(e.rewards)
            e.latents = [np.full(2, .2 + index*.1, np.float32)] * len(e.rewards)
        _, advantages, _ = trajectory_advantages(episodes, "R1", 2, 5, 8, [3, 15])
        terms = [expected.log_probability(torch.tensor(np.asarray(e.observations)),
                                         torch.tensor(np.asarray(e.latents))).sum() * float(a)
                 for e, a in zip(episodes, advantages)]
        optimizer = torch.optim.SGD(expected.parameters(), lr=.001)
        optimizer.zero_grad()
        (-torch.stack(terms).mean()).backward()
        optimizer.step()
        critic = copy.deepcopy(policy.critic.state_dict())
        update_trajectories(policy, torch.optim.SGD(policy.parameters(), lr=.001), episodes,
                            "R1", 2, 5, 8, [3, 15])
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[name], rtol=1e-5, atol=1e-7)
        for name, value in critic.items():
            self.assertTrue(torch.equal(value, policy.critic.state_dict()[name]))

    def test_reward_controls_and_diagnostics_preserve_learning_path(self):
        torch.set_num_threads(1)
        envs = [CarRacingStateEnvironment(horizon=8) for _ in range(2)]
        try:
            policy = Policy()
            clone = copy.deepcopy(policy)
            torch.manual_seed(123)
            plain, _ = collect(policy, envs, 16)
            rng_plain = torch.get_rng_state()
            torch.manual_seed(123)
            diagnostics = {}
            instrumented, _ = collect(clone, envs, 16, diagnostics=diagnostics)
            self.assertTrue(torch.equal(rng_plain, torch.get_rng_state()))
            for original, observed in zip(plain, instrumented):
                np.testing.assert_array_equal(original.latents, observed.latents)
                np.testing.assert_array_equal(original.rewards, observed.rewards)
            b, _ = prepare_batch(plain, "B", 2, 5, 8, [3, 15], .95)
            e, _ = prepare_batch(instrumented, "E", 2, 5, 8, [3, 15], .95)
            for key in b:
                np.testing.assert_array_equal(b[key], e[key])
            torch.manual_seed(321)
            update(policy, torch.optim.Adam(policy.parameters(), lr=3e-4), b, epochs=2)
            rng_plain = torch.get_rng_state()
            torch.manual_seed(321)
            update(clone, torch.optim.Adam(clone.parameters(), lr=3e-4), e, epochs=2, diagnostics=diagnostics)
            self.assertTrue(torch.equal(rng_plain, torch.get_rng_state()))
            for key, value in policy.state_dict().items():
                self.assertTrue(torch.equal(value, clone.state_dict()[key]), key)
            self.assertTrue(all(np.isfinite(value) for value in diagnostics.values()))
            self.assertGreater(diagnostics["actor_grad_norm"], 0)
            self.assertIn("action_mean/brake", diagnostics)
            failures = [episode(2, 1), episode(2, 0)]
            f, _ = prepare_batch(failures, "F", 2, 5, 512, [3, 15], .95)
            expected, _ = prepare_batch(failures, "B", 0, 5, 512, [3, 15], .95)
            np.testing.assert_array_equal(f["advantages"], expected["advantages"])
        finally:
            for env in envs:
                env.close()

    def test_suite_skips_completed_seed_and_resumes_unfinished_seed(self):
        from rl_lab.car_racing_research import Config, main
        config = Config(methods=["B", "A"], seeds=[0], total_steps=8, num_envs=2)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "experiment.toml"
            config_path.write_text('methods = ["B", "A"]\nseeds = [0]\ntotal_steps = 8\nnum_envs = 2\n')
            (root / "config.json").write_text(json.dumps(asdict(config)))
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps({"track_seed": 42, "horizon": 512, "boundaries": [3., 15.]}))
            metrics = {name: 0. for name in ("progress", "mean_speed", "failure_rate", "stationary_rate",
                                           "center_deviation", "auxiliary_reward", "objective")}
            for method, steps in (("B", 8), ("A", 4)):
                directory = root / method / "seed-0"
                directory.mkdir(parents=True)
                torch.save({"config": asdict(config), "boundaries": [3., 15.],
                            "method": method, "seed": 0, "steps": steps}, directory / "checkpoint.pt")
                if method == "B":
                    (directory / "summary.json").write_text(json.dumps({"steps": 8, **metrics}))

            def finish(config, method, seed, directory, boundaries, checkpoint):
                self.assertEqual(method, "A")
                self.assertEqual(checkpoint, directory / "checkpoint.pt")
                (directory / "summary.json").write_text(json.dumps({"steps": 8, **metrics}))

            with patch("sys.argv", ["research", "train", "--config", str(config_path),
                                    "--output", str(root), "--calibration", str(calibration), "--continue-suite"]), \
                    patch("rl_lab.car_racing_research.train_one", side_effect=finish) as train, \
                    patch("rl_lab.car_racing_research.plot"):
                main()
            self.assertEqual(train.call_count, 1)
            report = json.loads((root / "comparison.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["pending"], [])
            self.assertIn("A_minus_B", report["paired_mean_differences"])

    def test_leave_one_out_fixed_denominator_and_singletons(self):
        episodes = [episode(0, 0), episode(0, 1, .5), episode(10, 1)]
        h, f, _ = conditional_corrections(episodes, 512, [5, 15])
        np.testing.assert_allclose(f, [1, 0, 0])
        np.testing.assert_allclose(h, [2/512, 4/512, 0])
        self.assertEqual(episodes[0].metrics(512)["auxiliary_reward"], 4/512)
        episodes[1].budget_cutoff = True
        h, f, _ = conditional_corrections(episodes, 512, [5, 15])
        np.testing.assert_array_equal(f, 0)
        np.testing.assert_array_equal(h, 0)

    def test_actor_correction_is_not_repeated_reward_or_critic_target(self):
        episodes = [episode(0, 0), episode(0, 1)]
        batches = {method: prepare_batch(episodes, method, 2, 5, 512, [5, 15], .95)[0]
                   for method in "ABCD"}
        np.testing.assert_array_equal(batches["B"]["returns"], batches["D"]["returns"])
        np.testing.assert_allclose(batches["C"]["advantages"][:4] - batches["B"]["advantages"][:4], 5)
        np.testing.assert_allclose(batches["D"]["advantages"][:4] - batches["C"]["advantages"][:4], -8/512, atol=1e-6)
        np.testing.assert_array_equal(batches["A"]["advantages"][:4], batches["A"]["advantages"][4:])

    def test_action_bounds_and_all_methods_train(self):
        torch.set_num_threads(1)
        policy = Policy()
        actions = policy.action(torch.tensor([[-100., -100., 100.], [100., 100., -100.]]))
        self.assertTrue(torch.all(actions >= torch.tensor([-1., 0., 0.])))
        self.assertTrue(torch.all(actions <= 1))
        envs = [CarRacingStateEnvironment(horizon=8) for _ in range(2)]
        try:
            episodes, steps = collect(policy, envs, 16)
            self.assertEqual(steps, 16)
            for method in "ABCD":
                with self.subTest(method=method):
                    batch, _ = prepare_batch(episodes, method, 2, 5, 8, [5, 15], .95)
                    before = policy.actor[-1].weight.detach().clone()
                    loss = update(policy, torch.optim.Adam(policy.parameters(), lr=3e-4), batch, epochs=1)
                    self.assertTrue(np.isfinite(loss))
                    self.assertFalse(torch.equal(before, policy.actor[-1].weight))
            episodes, steps = collect(policy, envs, 3)
            self.assertEqual(steps, 3)
            self.assertTrue(all(e.budget_cutoff for e in episodes))
        finally:
            for env in envs:
                env.close()


if __name__ == "__main__":
    unittest.main()
