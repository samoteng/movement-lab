"""Vector geometry helpers for joint angles."""

import math

import numpy as np


def joint_angle(a, b, c) -> float:
    """Return the angle ABC in degrees, measured at vertex ``b``.

    ``a``, ``b`` and ``c`` are 2D (or 3D) points. For the knee: a = hip,
    b = knee, c = ankle. A straight leg is ~180 degrees, a deep squat ~70.

    Uses cos(theta) = (BA . BC) / (|BA| |BC|). Returns NaN if two points
    coincide (the angle is undefined).
    """
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return math.nan
    # Clip guards against floating-point values like 1.0000000002,
    # which would make arccos return NaN.
    cos_theta = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))
