"""Sagittal-plane (x: forward, z: up) models of Unitree A2 and G1.

Joint names, joint limits, effort/velocity limits, link masses, centers of mass
and pitch inertias are taken from Unitree's official models:

- A2: unitreerobotics/unitree_ros  robots/a2_description/urdf/a2.urdf
      (damping / frictionloss / armature from robots/a2_description/a2.xml)
- G1: unitreerobotics/unitree_mujoco  unitree_robots/g1/g1_29dof.xml
      (velocity limits from unitree_ros robots/g1_description/g1_29dof.urdf)

Only joints rotating about the pitch (y) axis are kept. Out-of-plane joints
(hip roll/yaw, ankle roll, waist yaw/roll, shoulder roll/yaw, wrists) are locked
at zero and their links are lumped into the nearest pitch link, so masses and
pitch inertias stay exact for that locked pose. Left and right limbs share the
plane and do not collide with each other.

Joint angles use the Unitree convention: a positive angle rotates about +y,
i.e. a positive hip/thigh pitch swings the foot backward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Vec2 = tuple[float, float]


@dataclass(frozen=True)
class Part:
    """A rigid piece of a link, with its inertial data from the official model."""

    origin: Vec2  # Part frame origin in the 2D link frame (x, z).
    mass: float
    com: Vec2  # Center of mass in the part frame (x, z).
    diaginertia: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # (w, x, y, z)

    def pitch_inertia(self) -> float:
        w, x, y, z = self.quat
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        row = (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
        return sum(r * r * d for r, d in zip(row, self.diaginertia))


@dataclass(frozen=True)
class Box:
    center: Vec2
    size: Vec2  # Full extent (x, z) before rotation.
    angle: float = 0.0  # Counter-clockwise in the x-z view; a URDF pitch p is -p.


@dataclass(frozen=True)
class Circle:
    center: Vec2
    radius: float


Shape = Box | Circle


def segment(start: Vec2, end: Vec2, width: float) -> Box:
    """Box covering the line from start to end."""
    dx, dz = end[0] - start[0], end[1] - start[1]
    return Box(
        center=((start[0] + end[0]) / 2, (start[1] + end[1]) / 2),
        size=(width, math.hypot(dx, dz)),
        angle=math.atan2(dx, -dz),
    )


@dataclass(frozen=True)
class Joint:
    name: str
    lower: float
    upper: float
    effort: float
    velocity: float
    kp: float
    kd: float
    default: float
    damping: float
    frictionloss: float
    armature: float


@dataclass(frozen=True)
class Link:
    name: str
    parts: tuple[Part, ...]
    shapes: tuple[Shape, ...]
    parent: str | None = None
    joint: Joint | None = None
    anchor: Vec2 = (0.0, 0.0)  # Joint position in the parent link frame.
    foot: Shape | None = None  # Contact with this shape counts as a foot contact.
    # Sole point for foot height and slip velocity; a circular foot uses its lowest point.
    foot_point: Vec2 | None = None
    terminate_on_contact: bool = False
    penalize_contact: bool = False


@dataclass(frozen=True)
class Robot:
    name: str
    links: tuple[Link, ...]  # Parents come before their children.
    sim_dt: float
    decimation: int
    action_scale: float
    base_height_target: float | None
    max_pitch: float
    command_range: Vec2
    reward_weights: dict[str, float]
    gait_period: float | None = None
    gait_offsets: tuple[float, ...] = ()
    feet_swing_height: float = 0.0
    feet_air_time_target: float = 0.5
    tracking_sigma: float = 0.25
    soft_dof_pos_limit: float = 0.9
    friction: float = 1.0

    @property
    def joints(self) -> tuple[Joint, ...]:
        return tuple(link.joint for link in self.links if link.joint is not None)


# --------------------------------------------------------------------------- A2


def _a2_hip(x: float, com: Vec2, iyy: float) -> Part:
    # The hip (roll) link is locked, so it moves with the trunk.
    return Part((x, 0.0), 1.620, com, (0.0, iyy, 0.0))


def _a2_leg(prefix: str, hip_x: float, thigh_lower: float, thigh_upper: float,
            thigh_mass: float, thigh_default: float) -> tuple[Link, Link]:
    thigh = Link(
        name=f"{prefix}_thigh",
        parent="base",
        anchor=(hip_x, 0.0),
        joint=Joint(f"{prefix}_thigh_joint", thigh_lower, thigh_upper, 120.0, 22.0,
                    kp=100.0, kd=2.5, default=thigh_default,
                    damping=0.2, frictionloss=1.0, armature=0.03),
        parts=(Part((0.0, 0.0), thigh_mass, (-3.268e-3, -53.896e-3),
                    (29271.794e-6, 26828.777e-6, 5121.720e-6)),),
        shapes=(
            Circle((0.0, 0.0), 0.048),
            Box((-0.025, -0.09), (0.055, 0.17), -0.01),
            Box((-0.022, -0.27), (0.017, 0.05), 0.75),
        ),
        penalize_contact=True,
    )
    foot = Circle((0.0, -0.275), 0.032)
    calf = Link(
        name=f"{prefix}_calf",
        parent=f"{prefix}_thigh",
        anchor=(0.0, -0.275),
        joint=Joint(f"{prefix}_calf_joint", -2.77, -0.54, 180.0, 14.6667,
                    kp=100.0, kd=2.5, default=-1.5,
                    damping=1.0, frictionloss=3.0, armature=0.03),
        parts=(
            Part((0.0, 0.0), 0.361, (12.515e-3, -117.649e-3),
                 (3869.035e-6, 3945.295e-6, 150.991e-6)),
            # The foot is fixed to the calf.
            Part((0.0, -0.275), 0.046, (-7.846e-3, -9.403e-3),
                 (13.994e-6, 14.434e-6, 15.404e-6)),
        ),
        shapes=(
            Box((0.018, -0.08), (0.024, 0.1), 0.24),
            Box((0.033, -0.17), (0.022, 0.08), 0.03),
            Box((0.029, -0.236), (0.02, 0.06), -0.2),
            Box((0.008, -0.23), (0.01, 0.06), -0.68),
            foot,
        ),
        foot=foot,
        penalize_contact=True,
    )
    return thigh, calf


def make_a2() -> Robot:
    base = Link(
        name="base",
        parts=(
            Part((0.0, 0.0), 19.651, (6.982591e-3, 12.889523e-3),
                 (141775328.248061e-9, 407724601.564754e-9, 472247985.516800e-9)),
            _a2_hip(0.25944, (-2.408e-3, 0.239e-3), 1633.309e-6),  # FL
            _a2_hip(0.25944, (-2.408e-3, 0.239e-3), 1633.309e-6),  # FR
            _a2_hip(-0.25944, (3.270e-3, -0.097e-3), 1625.457e-6),  # RL
            _a2_hip(-0.25944, (3.270e-3, -0.097e-3), 1625.457e-6),  # RR
        ),
        shapes=(
            Box((0.0, 0.007), (0.24, 0.17)),
            Box((0.25, 0.119), (0.08, 0.02)),
            Box((-0.22, 0.119), (0.05, 0.016), 0.03),
            Box((0.365, 0.1), (0.06, 0.01), 0.7),
            Box((-0.31, 0.112), (0.045, 0.01), -0.7),
        ),
        terminate_on_contact=True,
    )
    legs: list[Link] = []
    for prefix, hip_x, lower, upper, thigh_mass in (
        ("FL", 0.25944, -2.34, 3.15, 3.079),
        ("FR", 0.25944, -2.34, 3.15, 3.077),
        ("RL", -0.25944, -1.56, 3.94, 3.079),
        ("RR", -0.25944, -1.56, 3.94, 3.077),
    ):
        legs.extend(_a2_leg(prefix, hip_x, lower, upper, thigh_mass, thigh_default=0.8))
    # Thighs first, then calves, matching Unitree's per-joint ordering per leg.
    ordered = [base]
    for prefix in ("FL", "FR", "RL", "RR"):
        ordered.extend(link for link in legs if link.name.startswith(prefix))
    return Robot(
        name="a2",
        links=tuple(ordered),
        sim_dt=0.005,
        decimation=4,
        action_scale=0.25,
        base_height_target=None,  # Standing height of the default pose.
        max_pitch=1.0,
        command_range=(0.5, 1.5),
        # legged_gym (Go2 / A1) defaults, translated to the terms available in 2D.
        reward_weights={
            "tracking_lin_vel": 1.0,
            "lin_vel_z": -2.0,
            "ang_vel_pitch": -0.05,
            "orientation": -1.0,
            "base_height": 0.0,
            "torques": -0.0002,
            "dof_vel": 0.0,
            "dof_acc": -2.5e-7,
            "action_rate": -0.01,
            "dof_pos_limits": -10.0,
            "collision": -1.0,
            "feet_air_time": 1.0,
            "contact_no_vel": 0.0,
            "feet_swing_height": 0.0,
            "contact": 0.0,
            "alive": 0.0,
            "termination": 0.0,
        },
    )


# --------------------------------------------------------------------------- G1


def _g1_leg(side: str) -> tuple[Link, Link, Link]:
    thigh = Link(
        name=f"{side}_thigh",
        parent="pelvis",
        anchor=(0.0, -0.1027),
        joint=Joint(f"{side}_hip_pitch_joint", -2.5307, 2.8798, 88.0, 32.0,
                    kp=100.0, kd=2.0, default=-0.1,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(
            Part((0.0, 0.0), 1.35, (0.002741, -0.02606),
                 (0.00181517, 0.00153422, 0.00116212),
                 (0.954862, 0.293964, 0.0302556, 0.030122)),
            Part((0.0, -0.030465), 1.52, (0.029812, -0.087934),
                 (0.00254986, 0.00241169, 0.00148755),
                 (0.977808, -1.97119e-05, 0.205576, -0.0403793)),
            Part((0.025001, -0.154585), 1.702, (-0.057709, -0.15078),
                 (0.00776166, 0.00717575, 0.00160139),
                 (0.600598, 0.15832, 0.223482, 0.751181)),
        ),
        shapes=(segment((0.0, -0.02), (-0.053272, -0.31), 0.09),),
        penalize_contact=True,
    )
    shin = Link(
        name=f"{side}_shin",
        parent=f"{side}_thigh",
        anchor=(-0.053272, -0.331925),
        joint=Joint(f"{side}_knee_joint", -0.087267, 2.8798, 139.0, 20.0,
                    kp=150.0, kd=4.0, default=0.3,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(Part((0.0, 0.0), 1.932, (0.005457, -0.12074),
                    (0.0113804, 0.0112778, 0.00146458),
                    (0.923418, -0.0327699, 0.0158246, 0.382067)),),
        shapes=(segment((0.0, -0.02), (0.0, -0.27), 0.07),),
        penalize_contact=True,
    )
    # Sole: the four 5 mm collision spheres of ankle_roll_link span x -0.05..0.12.
    sole = Box((0.035, -0.036279), (0.17, 0.032558))
    foot = Link(
        name=f"{side}_foot",
        parent=f"{side}_shin",
        anchor=(0.0, -0.30001),
        joint=Joint(f"{side}_ankle_pitch_joint", -0.87267, 0.5236, 50.0, 30.0,
                    kp=40.0, kd=2.0, default=-0.2,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(
            Part((0.0, 0.0), 0.074, (-0.007269, 0.011137),
                 (1.89e-05, 1.40805e-05, 6.9195e-06),
                 (0.603053, 0.369225, 0.369225, 0.603053)),
            Part((0.0, -0.017558), 0.608, (0.026505, -0.016425),
                 (0.00167218, 0.0016161, 0.000217621),
                 (-0.000481092, 0.728482, -0.000618967, 0.685065)),
        ),
        shapes=(sole,),
        foot=sole,
        foot_point=(0.035, -0.052558),
    )
    return thigh, shin, foot


def _g1_arm(side: str) -> tuple[Link, Link]:
    upper = Link(
        name=f"{side}_upper_arm",
        parent="torso",
        anchor=(0.0039563, 0.23778),
        joint=Joint(f"{side}_shoulder_pitch_joint", -3.0892, 2.6704, 25.0, 37.0,
                    kp=40.0, kd=1.0, default=0.3,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(
            Part((0.0, 0.0), 0.718, (0.0, -0.011628),
                 (0.000465864, 0.000432842, 0.000406394),
                 (0.654152, 0.0130458, -0.326267, 0.68225)),
            Part((0.0, -0.013831), 0.643, (-0.000227, -0.063243),
                 (0.000691311, 0.000618011, 0.000388977),
                 (0.701256, -0.0196223, -0.00710317, 0.712604)),
            Part((0.0, -0.117031), 0.734, (0.010773, -0.072009),
                 (0.00106187, 0.00103217, 0.000400661),
                 (0.716879, -0.0964829, -0.0679942, 0.687134)),
        ),
        shapes=(segment((0.0, 0.0), (0.015783, -0.197549), 0.06),),
        penalize_contact=True,
    )
    forearm = Link(
        name=f"{side}_forearm",
        parent=f"{side}_upper_arm",
        anchor=(0.015783, -0.197549),
        joint=Joint(f"{side}_elbow_joint", -1.0472, 2.0944, 25.0, 37.0,
                    kp=40.0, kd=1.0, default=0.9,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(
            Part((0.0, 0.0), 0.6, (0.064956, -0.010062),
                 (0.000443035, 0.000421612, 0.000259353),
                 (0.541765, 0.636132, 0.388821, 0.388129)),
            Part((0.1, -0.01), 0.085445, (0.0171394, 4.8864e-07),
                 (5.48211e-05, 4.96646e-05, 3.57798e-05),
                 (0.575338, 0.411667, -0.574906, 0.411094)),
            Part((0.138, -0.01), 0.48405, (0.0229999, -0.00111658),
                 (0.000430353, 0.000429873, 0.000164648),
                 (0.249998, 0.661363, 0.293036, 0.643608)),
            Part((0.184, -0.01), 0.254576, (0.0708244, 0.00161742),
                 (0.000646113, 0.000559993, 0.000147566),
                 (0.510571, 0.526295, 0.468078, 0.493188)),
        ),
        shapes=(segment((0.0, 0.0), (0.26, -0.01), 0.05),),
        penalize_contact=True,
    )
    return upper, forearm


def make_g1() -> Robot:
    pelvis = Link(
        name="pelvis",
        parts=(
            Part((0.0, 0.0), 3.813, (0.0, -0.07605),
                 (0.010549, 0.0093089, 0.0079184), (1.0, 0.0, -0.000399148, 0.0)),
            # waist_yaw_link and waist_roll_link are locked to the pelvis.
            Part((0.0, 0.0), 0.244, (0.003964, 0.018769),
                 (0.000158561, 0.000124229, 9.67669e-05),
                 (-0.0178291, 0.628464, 0.0282471, 0.777121)),
            Part((-0.0039635, 0.035), 0.047, (0.0, 0.010111),
                 (7.515e-06, 6.40206e-06, 3.98394e-06), (0.99979, 0.020492, 0.0, 0.0)),
        ),
        shapes=(Box((0.0, -0.05), (0.15, 0.16)),),
        terminate_on_contact=True,
    )
    torso = Link(
        name="torso",
        parent="pelvis",
        anchor=(-0.0039635, 0.054),
        joint=Joint("waist_pitch_joint", -0.52, 0.52, 50.0, 30.0,
                    kp=200.0, kd=5.0, default=0.0,
                    damping=0.05, frictionloss=0.2, armature=0.01),
        parts=(Part((0.0, 0.0), 9.598, (0.00331658, 0.179856),
                    (0.12407, 0.111951, 0.0325382),
                    (0.999831, 0.000376204, 0.0179895, -0.00377704)),),
        shapes=(Box((0.0, 0.17), (0.16, 0.30)), Circle((0.01, 0.40), 0.075)),
        terminate_on_contact=True,
    )
    left_leg = _g1_leg("left")
    right_leg = _g1_leg("right")
    left_arm = _g1_arm("left")
    right_arm = _g1_arm("right")
    return Robot(
        name="g1",
        # Same joint order as Unitree's G1 (legs, waist, arms) restricted to pitch.
        links=(pelvis, *left_leg, *right_leg, torso, *left_arm, *right_arm),
        sim_dt=0.005,
        decimation=4,
        action_scale=0.25,
        base_height_target=0.78,
        max_pitch=1.0,
        command_range=(0.3, 0.8),
        gait_period=0.8,
        gait_offsets=(0.0, 0.5),
        # unitree_rl_gym measures 0.08 m at ankle_roll_link, which sits 0.035 m
        # above the sole; this is the same clearance measured at the sole.
        feet_swing_height=0.045,
        # unitree_rl_gym G1 defaults, translated to the terms available in 2D.
        reward_weights={
            "tracking_lin_vel": 1.0,
            "lin_vel_z": -2.0,
            "ang_vel_pitch": -0.05,
            "orientation": -1.0,
            "base_height": -10.0,
            "torques": 0.0,
            "dof_vel": -1e-3,
            "dof_acc": -2.5e-7,
            "action_rate": -0.01,
            "dof_pos_limits": -5.0,
            "collision": 0.0,
            "feet_air_time": 0.0,
            "contact_no_vel": -0.2,
            "feet_swing_height": -20.0,
            "contact": 0.18,
            "alive": 0.15,
            "termination": 0.0,
        },
    )


ROBOTS = {"a2": make_a2, "g1": make_g1}
