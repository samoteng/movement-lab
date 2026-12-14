"""Squat repetition counting: exponential smoothing + a two-state machine with hysteresis."""

import math

UP = "UP"
DOWN = "DOWN"


class SquatCounter:
    """Counts squats from a stream of knee angles (degrees).

    State machine:
        UP   --(smoothed angle < down_threshold)--> DOWN
        DOWN --(smoothed angle > up_threshold)----> UP   (+1 rep)

    The gap between the two thresholds is the hysteresis band: noise around
    a single threshold cannot cause repeated flips, and a partial squat that
    never goes below ``down_threshold`` is not counted.
    """

    def __init__(
        self,
        down_threshold: float = 100.0,
        up_threshold: float = 160.0,
        smoothing: float = 0.4,
    ) -> None:
        if not down_threshold < up_threshold:
            raise ValueError("down_threshold must be less than up_threshold")
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        self.down_threshold = down_threshold
        self.up_threshold = up_threshold
        self.smoothing = smoothing  # EMA weight on the newest sample (1 = no smoothing)
        self.reset()

    def reset(self) -> None:
        self.reps = 0
        self.state = UP
        self.angle: float | None = None  # smoothed knee angle

    def update(self, raw_angle: float | None) -> bool:
        """Feed one frame's knee angle. Returns True if a rep was just completed.

        Pass None (or NaN) when the leg isn't reliably visible: the counter
        simply holds its current state rather than guessing.
        """
        if raw_angle is None or math.isnan(raw_angle):
            return False

        if self.angle is None:
            self.angle = raw_angle
        else:
            # Exponential moving average: y_t = a * x_t + (1 - a) * y_{t-1}
            self.angle = self.smoothing * raw_angle + (1 - self.smoothing) * self.angle

        if self.state == UP and self.angle < self.down_threshold:
            self.state = DOWN
        elif self.state == DOWN and self.angle > self.up_threshold:
            self.state = UP
            self.reps += 1
            return True
        return False
