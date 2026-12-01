from .base import Environment
from .car_racing import CarRacingEnvironment
from .cartpole import CartPoleEnvironment
from .cartpole_pixels import CartPolePixelsEnvironment


def make_environment(name: str) -> Environment:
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
