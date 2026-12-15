"""Fast 2D (sagittal-plane) locomotion sandbox for reward design, built on Box2D.

The policy outputs joint position offsets. A PD controller with the robot's
gains runs at ``sim_dt`` for ``decimation`` substeps per action, like
legged_gym. Reward terms follow legged_gym's definitions and are scaled by the
control period, so weights can be moved to and from legged_gym-style configs.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
from Box2D import (
    b2CircleShape,
    b2EdgeShape,
    b2FixtureDef,
    b2MassData,
    b2PolygonShape,
    b2RevoluteJointDef,
    b2World,
)
from numpy.typing import NDArray

from .robots2d import ROBOTS, Box, Circle, Robot, Shape

GROUND_CATEGORY = 0x0001
ROBOT_CATEGORY = 0x0002
GRAVITY = 9.81

OPTION_KEYS = {
    "reward_weights",
    "command_range",
    "episode_seconds",
    "only_positive_rewards",
    "initial_joint_noise",
    "action_clip",
    "velocity_iterations",
    "position_iterations",
}


def _box_vertices(box: Box) -> list[tuple[float, float]]:
    half_x, half_z = box.size[0] / 2, box.size[1] / 2
    cos, sin = math.cos(box.angle), math.sin(box.angle)
    return [
        (box.center[0] + x * cos - z * sin, box.center[1] + x * sin + z * cos)
        for x, z in ((-half_x, -half_z), (half_x, -half_z), (half_x, half_z), (-half_x, half_z))
    ]


def _lowest_point(shape: Shape, position: NDArray[np.float64], angle: float) -> float:
    cos, sin = math.cos(angle), math.sin(angle)
    if isinstance(shape, Circle):
        x, z = shape.center
        return position[1] + x * sin + z * cos - shape.radius
    return min(position[1] + x * sin + z * cos for x, z in _box_vertices(shape))


def _rotate(vector: tuple[float, float], angle: float) -> NDArray[np.float64]:
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array((vector[0] * cos - vector[1] * sin, vector[0] * sin + vector[1] * cos))


class Box2DLocomotionEnvironment:
    continuous = True

    def __init__(self, robot: str | Robot, options: dict[str, Any] | None = None) -> None:
        spec = ROBOTS[robot]() if isinstance(robot, str) else robot
        options = dict(options or {})
        unknown = set(options) - OPTION_KEYS
        if unknown:
            raise ValueError(f"Unknown environment options: {sorted(unknown)}")
        weights = dict(spec.reward_weights)
        for name, weight in options.get("reward_weights", {}).items():
            if name not in weights:
                raise ValueError(f"Unknown reward term: {name}")
            weights[name] = float(weight)
        if "command_range" in options:
            low, high = options["command_range"]
            spec = replace(spec, command_range=(float(low), float(high)))
        self.robot = replace(spec, reward_weights=weights)

        self._links = self.robot.links
        joints = self.robot.joints
        self.joint_names = tuple(joint.name for joint in joints)
        self._lower = np.array([joint.lower for joint in joints])
        self._upper = np.array([joint.upper for joint in joints])
        self._effort = np.array([joint.effort for joint in joints])
        self._velocity_limit = np.array([joint.velocity for joint in joints])
        self._kp = np.array([joint.kp for joint in joints])
        self._kd = np.array([joint.kd for joint in joints])
        self._damping = np.array([joint.damping for joint in joints])
        self.default_joint_positions = np.array([joint.default for joint in joints])
        middle = (self._lower + self._upper) / 2
        half_range = (self._upper - self._lower) / 2 * self.robot.soft_dof_pos_limit
        self._soft_lower = middle - half_range
        self._soft_upper = middle + half_range

        self._links_by_name = {link.name: link for link in self._links}
        self._feet = [link for link in self._links if link.foot is not None]
        self.control_dt = self.robot.sim_dt * self.robot.decimation
        self._max_steps = round(float(options.get("episode_seconds", 20.0)) / self.control_dt)
        self._only_positive = bool(options.get("only_positive_rewards", False))
        self._initial_noise = float(options.get("initial_joint_noise", 0.05))
        self._action_clip = float(options.get("action_clip", 5.0))
        self._velocity_iterations = int(options.get("velocity_iterations", 10))
        self._position_iterations = int(options.get("position_iterations", 4))

        self._mass_properties = {}
        for link in self._links:
            mass = sum(part.mass for part in link.parts)
            center = sum(
                np.array(part.origin) * part.mass + np.array(part.com) * part.mass
                for part in link.parts
            ) / mass
            inertia = sum(
                part.pitch_inertia()
                + part.mass
                * float(np.sum((np.array(part.origin) + np.array(part.com) - center) ** 2))
                for part in link.parts
            )
            if link.joint is not None:
                # Rotor inertia reflected through the gearbox.
                inertia += link.joint.armature
            self._mass_properties[link.name] = (mass, center, inertia)
        self.total_mass = sum(mass for mass, _, _ in self._mass_properties.values())

        self.base_height_target = self.robot.base_height_target
        if self.base_height_target is None:
            positions, _ = self._forward_kinematics(self.default_joint_positions)
            self.base_height_target = positions[self._links[0].name][1]

        size = len(joints)
        gait = 2 if self.robot.gait_period else 0
        self.observation_shape = (6 + 3 * size + gait,)
        self.action_size = size

        self._world = b2World(gravity=(0.0, -GRAVITY), doSleep=False)
        self._world.CreateStaticBody(
            fixtures=b2FixtureDef(
                # Box2D keeps a 0.01 m skin around edges; lower the edge so the
                # contact surface sits at z = 0 within ~5 mm.
                shape=b2EdgeShape(vertices=[(-50.0, -0.01), (1000.0, -0.01)]),
                friction=self.robot.friction,
                categoryBits=GROUND_CATEGORY,
            )
        )
        self._bodies: dict[str, Any] = {}
        self._box2d_joints: list[Any] = []
        self._rng = np.random.default_rng(0)
        self.reward_terms: dict[str, float] = {}
        self.episode_reward_terms: dict[str, float] = {}
        self.raw_reward_terms: dict[str, float] = {}
        self.terminated = False
        self.truncated = False

    # ------------------------------------------------------------------ build

    def _forward_kinematics(
        self, joint_positions: NDArray[np.float64]
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, float]]:
        """Origins and Box2D angles of all links with the base at height 0."""
        positions: dict[str, NDArray[np.float64]] = {}
        angles: dict[str, float] = {}
        index = 0
        for link in self._links:
            if link.parent is None:
                positions[link.name] = np.zeros(2)
                angles[link.name] = 0.0
                continue
            parent_angle = angles[link.parent]
            positions[link.name] = positions[link.parent] + _rotate(link.anchor, parent_angle)
            # Unitree joints rotate about +y, which is clockwise in this x-z view.
            angles[link.name] = parent_angle - float(joint_positions[index])
            index += 1
        lowest = min(
            _lowest_point(shape, positions[link.name], angles[link.name])
            for link in self._links
            for shape in link.shapes
        )
        for position in positions.values():
            position[1] -= lowest
        return positions, angles

    def _create_robot(self, joint_positions: NDArray[np.float64]) -> None:
        for body in self._bodies.values():
            self._world.DestroyBody(body)
        self._bodies = {}
        self._box2d_joints = []
        positions, angles = self._forward_kinematics(joint_positions)
        for link in self._links:
            body = self._world.CreateDynamicBody(
                position=tuple(positions[link.name] + (0.0, 0.002)),
                angle=angles[link.name],
            )
            for shape in link.shapes:
                if isinstance(shape, Circle):
                    geometry = b2CircleShape(radius=shape.radius, pos=shape.center)
                else:
                    geometry = b2PolygonShape(vertices=_box_vertices(shape))
                fixture = body.CreateFixture(
                    b2FixtureDef(
                        shape=geometry,
                        density=1.0,
                        friction=self.robot.friction,
                        categoryBits=ROBOT_CATEGORY,
                        maskBits=GROUND_CATEGORY,
                    )
                )
                fixture.userData = (link.name, shape is link.foot)
            mass, center, inertia = self._mass_properties[link.name]
            mass_data = b2MassData()
            mass_data.mass = mass
            mass_data.center = (float(center[0]), float(center[1]))
            # Box2D expects the inertia about the body origin.
            mass_data.I = inertia + mass * float(center @ center)
            body.massData = mass_data
            self._bodies[link.name] = body
            if link.joint is not None:
                joint = link.joint
                self._box2d_joints.append(
                    self._world.CreateJoint(
                        b2RevoluteJointDef(
                            bodyA=self._bodies[link.parent],
                            bodyB=body,
                            localAnchorA=link.anchor,
                            localAnchorB=(0.0, 0.0),
                            referenceAngle=0.0,
                            enableLimit=True,
                            lowerAngle=-joint.upper,
                            upperAngle=-joint.lower,
                            # A motor held at zero speed acts as dry friction.
                            enableMotor=joint.frictionloss > 0,
                            motorSpeed=0.0,
                            maxMotorTorque=joint.frictionloss,
                        )
                    )
                )
        self._base = self._bodies[self._links[0].name]

    # ------------------------------------------------------------------ state

    @property
    def elapsed_seconds(self) -> float:
        return self._step_count * self.control_dt

    def joint_state(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Joint positions and velocities in the Unitree convention."""
        positions = np.array([-joint.angle for joint in self._box2d_joints])
        velocities = np.array([-joint.speed for joint in self._box2d_joints])
        return positions, velocities

    def link_position(self, name: str, local: tuple[float, float] = (0.0, 0.0)) -> NDArray[np.float64]:
        point = self._bodies[name].GetWorldPoint(local)
        return np.array((point[0], point[1]))

    def sole_position(self, name: str) -> NDArray[np.float64]:
        link = self._links_by_name[name]
        if isinstance(link.foot, Circle):
            center = self.link_position(name, link.foot.center)
            return center - (0.0, link.foot.radius)
        return self.link_position(name, link.foot_point)

    def _base_state(self) -> tuple[float, float, float, float, float, float]:
        angle = self._base.angle
        velocity = self._base.linearVelocity
        cos, sin = math.cos(angle), math.sin(angle)
        forward = velocity[0] * cos + velocity[1] * sin
        upward = -velocity[0] * sin + velocity[1] * cos
        return angle, forward, upward, self._base.angularVelocity, self._base.position[1], sin

    def _contacts(self) -> tuple[NDArray[np.bool_], int, bool]:
        foot_index = {link.name: index for index, link in enumerate(self._feet)}
        feet = np.zeros(len(self._feet), dtype=bool)
        penalized: set[str] = set()
        terminal = False
        for contact in self._world.contacts:
            if not contact.touching:
                continue
            for fixture in (contact.fixtureA, contact.fixtureB):
                if fixture.userData is None:
                    continue
                name, is_foot = fixture.userData
                if is_foot:
                    feet[foot_index[name]] = True
                elif self._links_by_name[name].terminate_on_contact:
                    terminal = True
                elif self._links_by_name[name].penalize_contact:
                    penalized.add(name)
        return feet, len(penalized), terminal

    def _observation(self) -> NDArray[np.float32]:
        angle, forward, upward, angular, _, sin = self._base_state()
        positions, velocities = self.joint_state()
        parts = [
            (forward * 2.0, upward * 2.0, angular * 0.25,
             -sin, -math.cos(angle), self.command * 2.0),
            positions - self.default_joint_positions,
            velocities * 0.05,
            self._last_action,
        ]
        if self.robot.gait_period:
            phase = 2 * math.pi * self._step_count * self.control_dt / self.robot.gait_period
            parts.append((math.sin(phase), math.cos(phase)))
        return np.concatenate([np.asarray(part, dtype=np.float32) for part in parts])

    # ------------------------------------------------------------- interface

    def reset(self, seed: int) -> NDArray[np.float32]:
        self._rng = np.random.default_rng(seed)
        noise = self._rng.uniform(-self._initial_noise, self._initial_noise, self.action_size)
        initial = np.clip(self.default_joint_positions + noise, self._lower, self._upper)
        self._create_robot(initial)
        low, high = self.robot.command_range
        self.command = float(self._rng.uniform(low, high))
        self._step_count = 0
        self._last_action = np.zeros(self.action_size)
        self._last_velocities = np.zeros(self.action_size)
        self._air_time = np.zeros(len(self._feet))
        self._torques = np.zeros(self.action_size)
        self.reward_terms = {}
        self.episode_reward_terms = {name: 0.0 for name in self.robot.reward_weights}
        self.raw_reward_terms = {}
        self.terminated = False
        self.truncated = False
        return self._observation()

    def step(self, action: list[float] | NDArray[np.float32]) -> tuple[NDArray[np.float32], float, bool]:
        action = np.clip(np.asarray(action, dtype=np.float64), -self._action_clip, self._action_clip)
        target = self.default_joint_positions + self.robot.action_scale * action
        for _ in range(self.robot.decimation):
            positions, velocities = self.joint_state()
            torques = self._kp * (target - positions) - self._kd * velocities
            torques = np.clip(torques, -self._effort, self._effort)
            # Motors cannot add torque in the direction of motion beyond their speed limit.
            over_speed = (np.abs(velocities) > self._velocity_limit) & (
                np.sign(torques) == np.sign(velocities)
            )
            torques[over_speed] = 0.0
            applied = torques - self._damping * velocities
            for joint, torque in zip(self._box2d_joints, applied):
                # Positive Unitree torque is clockwise on the child link.
                joint.bodyB.ApplyTorque(-float(torque), True)
                joint.bodyA.ApplyTorque(float(torque), True)
            self._world.Step(self.robot.sim_dt, self._velocity_iterations, self._position_iterations)
        self._torques = torques
        self._step_count += 1

        terms, terminated = self._rewards(action)
        self.raw_reward_terms = dict(terms)
        weights = self.robot.reward_weights
        self.reward_terms = {
            name: weights[name] * value * self.control_dt for name, value in terms.items()
        }
        for name, value in self.reward_terms.items():
            self.episode_reward_terms[name] += value
        reward = sum(self.reward_terms.values())
        if self._only_positive:
            reward = max(reward, 0.0)
        self._last_action = action
        truncated = self._step_count >= self._max_steps
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)
        return self._observation(), float(reward), bool(terminated or truncated)

    def step_detailed(self, action):
        """Preserve the legacy interface while exposing independent end reasons."""
        observation, reward, _ = self.step(action)
        _, forward, _, _, height, _ = self._base_state()
        return observation, reward, self.terminated, self.truncated, {
            "raw_reward_terms": dict(self.raw_reward_terms),
            "weighted_reward_terms": dict(self.reward_terms),
            "forward_velocity": forward,
            "base_height": height,
            "position": float(self._base.position[0]),
            "command": self.command,
            "remaining_time": max(0., 1-self._step_count/self._max_steps),
        }

    def _rewards(self, action: NDArray[np.float64]) -> tuple[dict[str, float], bool]:
        angle, forward, upward, angular, height, sin = self._base_state()
        positions, velocities = self.joint_state()
        feet_contact, collisions, contact_terminal = self._contacts()
        terminated = contact_terminal or abs(angle) > self.robot.max_pitch

        first_contact = feet_contact & (self._air_time > 0)
        self._air_time += self.control_dt
        air_time_reward = float(
            np.sum((self._air_time - self.robot.feet_air_time_target) * first_contact)
        ) * (self.command > 0.1)
        self._air_time[feet_contact] = 0.0

        slip = 0.0
        swing = 0.0
        for index, link in enumerate(self._feet):
            body = self._bodies[link.name]
            sole = self.sole_position(link.name)
            if feet_contact[index]:
                velocity = body.GetLinearVelocityFromWorldPoint(tuple(sole))
                slip += velocity[0] ** 2 + velocity[1] ** 2
            elif self.robot.gait_period:
                foot_height = sole[1]
                swing += (foot_height - self.robot.feet_swing_height) ** 2

        gait_match = 0.0
        if self.robot.gait_period:
            time = self._step_count * self.control_dt
            for index, offset in enumerate(self.robot.gait_offsets):
                stance = (time / self.robot.gait_period + offset) % 1.0 < 0.55
                gait_match += float(stance == feet_contact[index])
        terms = {
            "tracking_lin_vel": math.exp(-((self.command - forward) ** 2) / self.robot.tracking_sigma),
            "lin_vel_z": upward**2,
            "ang_vel_pitch": angular**2,
            "orientation": sin**2,
            "base_height": (height - self.base_height_target) ** 2,
            "torques": float(np.sum(self._torques**2)),
            "dof_vel": float(np.sum(velocities**2)),
            "dof_acc": float(np.sum(((velocities - self._last_velocities) / self.control_dt) ** 2)),
            "action_rate": float(np.sum((action - self._last_action) ** 2)),
            "dof_pos_limits": float(
                np.sum(np.clip(self._soft_lower - positions, 0.0, None))
                + np.sum(np.clip(positions - self._soft_upper, 0.0, None))
            ),
            "collision": float(collisions),
            "feet_air_time": air_time_reward,
            "contact_no_vel": slip,
            "feet_swing_height": swing,
            "contact": gait_match,
            "alive": 1.0,
            "termination": float(terminated),
        }
        self._last_velocities = velocities
        return terms, terminated

    def render(self, width: int = 640, height: int = 360, pixels_per_meter: float = 200.0) -> NDArray[np.uint8]:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (width, height), (245, 245, 240))
        draw = ImageDraw.Draw(image)
        camera_x = self._base.position[0]
        ground_y = height * 0.85

        def to_pixels(point: Any) -> tuple[float, float]:
            return (
                width / 2 + (point[0] - camera_x) * pixels_per_meter,
                ground_y - point[1] * pixels_per_meter,
            )

        draw.rectangle((0, ground_y, width, height), fill=(205, 200, 185))
        for meter in range(math.floor(camera_x - 3), math.ceil(camera_x + 3) + 1):
            x, _ = to_pixels((meter, 0.0))
            draw.line((x, ground_y, x, ground_y + 8), fill=(120, 115, 100), width=2)
        for link in self._links:
            body = self._bodies[link.name]
            fill = (70, 110, 170) if link.parent is None or link.terminate_on_contact else (90, 90, 95)
            for fixture in body.fixtures:
                shape = fixture.shape
                if isinstance(shape, b2CircleShape):
                    center = to_pixels(body.GetWorldPoint(shape.pos))
                    radius = shape.radius * pixels_per_meter
                    draw.ellipse(
                        (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
                        fill=fill,
                    )
                else:
                    draw.polygon([to_pixels(body.GetWorldPoint(v)) for v in shape.vertices], fill=fill)
        return np.asarray(image)

    def close(self) -> None:
        for body in self._bodies.values():
            self._world.DestroyBody(body)
        self._bodies = {}
        self._box2d_joints = []


__all__ = ["Box2DLocomotionEnvironment"]
