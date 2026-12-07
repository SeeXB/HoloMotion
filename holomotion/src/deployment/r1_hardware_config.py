"""Standalone R1 named-joint, HG slot, actuator and takeover contract."""

# Constants adapted from HoloSoma (Apache-2.0); see cpp/NOTICE.holosoma.
from dataclasses import dataclass

R1_DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "head_pitch_joint",
    "head_yaw_joint",
)
R1_JOINT_TO_DDS_SLOT = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    15,
    16,
    17,
    18,
    19,
    22,
    23,
    24,
    25,
    26,
    29,
    30,
)
R1_TRAINING_KP = (
    (100.0, 100.0, 100.0, 100.0, 40.0, 40.0) * 2
    + (100.0, 100.0)
    + (40.0, 40.0, 20.0, 20.0, 20.0, 40.0, 40.0, 20.0, 20.0, 20.0, 50.0, 10.0)
)
R1_TRAINING_KD = (2.0,) * 14 + (2.0, 2.0, 1.0, 1.0, 1.0) * 2 + (2.0, 0.1)
R1_EFFORT_LIMITS = (
    (60.0, 60.0, 60.0, 60.0, 50.0, 50.0) * 2
    + (60.0, 60.0)
    + (60.0, 60.0, 33.0, 33.0, 33.0, 60.0, 60.0, 33.0, 33.0, 33.0, 33.0, 33.0)
)
R1_LOWER_LIMITS = (
    -2.932153143,
    -1.047197551,
    -2.7402,
    -0.174532925,
    -0.87266,
    -0.2618,
    -2.932153143,
    -1.745329252,
    -2.7402,
    -0.17453,
    -0.87266,
    -0.261799388,
    -0.5236,
    -2.618,
    -3.1416,
    -0.22689,
    -1.9199,
    -0.97564,
    -1.9199,
    -3.1416,
    -2.47849,
    -1.9199,
    -0.97564,
    -1.9199,
    -0.62832,
    -2.0071,
)
R1_UPPER_LIMITS = (
    2.548180708,
    1.745329252,
    2.7402,
    2.42600766,
    0.57596,
    0.2618,
    2.548180708,
    1.047197551,
    2.7402,
    2.42600766,
    0.57596,
    0.261799388,
    0.5236,
    2.618,
    2.0944,
    2.4784,
    1.9199,
    2.1852,
    1.9199,
    2.0944,
    0.2268,
    1.9199,
    2.1852,
    1.9199,
    0.62832,
    2.0071,
)
R1_DEFAULT_ANGLES = (
    (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2
    + (0.0, 0.0)
    + (0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0)
)


@dataclass(frozen=True)
class R1HardwareConfig:
    joint2motor: tuple = R1_JOINT_TO_DDS_SLOT
    dof_names: tuple = R1_DOF_NAMES
    stiff_startup_kp: tuple = R1_TRAINING_KP
    stiff_startup_kd: tuple = R1_TRAINING_KD
    motor_kp: tuple = R1_TRAINING_KP
    motor_kd: tuple = R1_TRAINING_KD
