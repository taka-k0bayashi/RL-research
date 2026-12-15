from typing import Any

from .base import Environment
from .car_racing import CarRacingEnvironment
from .cartpole import CartPoleEnvironment
from .cartpole_pixels import CartPolePixelsEnvironment

LOCOMOTION_2D = {"a2_2d": "a2", "g1_2d": "g1"}


def make_environment(name: str, options: dict[str, Any] | None = None) -> Environment:
    if name in LOCOMOTION_2D:
        from .box2d_locomotion import Box2DLocomotionEnvironment

        return Box2DLocomotionEnvironment(LOCOMOTION_2D[name], options)
    if options:
        raise ValueError(f"{name} does not take environment options")
    if name == "car_racing":
        return CarRacingEnvironment()
    if name == "cartpole":
        return CartPoleEnvironment()
    if name == "cartpole_pixels":
        return CartPolePixelsEnvironment()
    if name == "point_maze":
        from .point_maze import PointMazeEnvironment

        return PointMazeEnvironment()
    if name == "minihack_room_5x5":
        from .minihack import MiniHackRoom5x5Environment

        return MiniHackRoom5x5Environment()
    raise ValueError(f"Unknown environment: {name}")


__all__ = ["Environment", "make_environment"]
