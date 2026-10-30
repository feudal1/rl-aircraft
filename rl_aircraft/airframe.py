"""Provisional geometry for the planned 5-inch aircraft model."""

import numpy as np

MOTOR_OFFSET = 0.078  # 220 mm diagonal motor-to-motor X frame
MOTOR_POSITIONS = np.array(
    [
        [MOTOR_OFFSET, MOTOR_OFFSET, 0.0],
        [MOTOR_OFFSET, -MOTOR_OFFSET, 0.0],
        [-MOTOR_OFFSET, MOTOR_OFFSET, 0.0],
        [-MOTOR_OFFSET, -MOTOR_OFFSET, 0.0],
    ],
    dtype=np.float64,
)
PROP_DIAMETER = 0.127  # 5 inches
PROP_RADIUS = PROP_DIAMETER / 2.0
FRAME_COLLISION_RADIUS = float(np.hypot(MOTOR_OFFSET, MOTOR_OFFSET) + PROP_RADIUS)
MOTOR_BELL_RADIUS = 0.011  # 2207 stator/bell envelope
