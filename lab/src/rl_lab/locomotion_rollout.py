"""Roll out a policy in a 2D locomotion environment and break down its reward."""

from __future__ import annotations

import argparse
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from rl_lab.envs import LOCOMOTION_2D, make_environment
from rl_lab.models import make_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=sorted(LOCOMOTION_2D))
    parser.add_argument("--config", type=Path, help="read environment and options from a training config")
    parser.add_argument("--model", type=Path, help="model.pt from a run; zero actions (stand) when omitted")
    parser.add_argument("--model-name", default="mlp_64x64")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--gif", type=Path, help="save the first episode as a GIF")
    args = parser.parse_args()

    options: dict[str, object] = {}
    environment_name = args.environment
    if args.config is not None:
        with args.config.open("rb") as file:
            raw = tomllib.load(file)
        environment_name = environment_name or raw["train"]["environment"]
        options = raw.get("environment_options", {})
    if environment_name not in LOCOMOTION_2D:
        parser.error("pass --environment or a --config for a 2D locomotion environment")

    environment = make_environment(environment_name, options)
    policy = None
    if args.model is not None:
        policy = make_model(args.model_name, environment.observation_shape, environment.action_size, True)
        policy.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
        policy.eval()

    frames = []
    steps = 0
    started = time.perf_counter()
    try:
        for episode in range(args.episodes):
            observation = environment.reset(args.seed + episode)
            total = 0.0
            done = False
            while not done:
                if policy is None:
                    action = np.zeros(environment.action_size)
                else:
                    with torch.inference_mode():
                        action = policy(torch.as_tensor(observation)).numpy()
                observation, reward, done = environment.step(action)
                total += reward
                steps += 1
                if args.gif is not None and episode == 0 and steps % 2 == 0:
                    frames.append(environment.render())
            print(
                f"episode={episode} command={environment.command:.2f}m/s "
                f"length={environment.elapsed_seconds:.2f}s return={total:.3f} "
                f"distance={environment.link_position(environment.robot.links[0].name)[0]:.2f}m"
            )
            for name, value in sorted(environment.episode_reward_terms.items(), key=lambda item: item[1]):
                if value != 0.0:
                    print(f"  {name:<18} {value:+.4f}")
    finally:
        elapsed = time.perf_counter() - started
        environment.close()
    print(f"steps={steps} steps_per_second={steps / elapsed:.0f} (policy included)")

    if frames:
        from PIL import Image

        images = [Image.fromarray(frame) for frame in frames]
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(
            args.gif,
            save_all=True,
            append_images=images[1:],
            duration=round(environment.control_dt * 2 * 1000),
            loop=0,
        )
        print(f"saved={args.gif}")


if __name__ == "__main__":
    main()
