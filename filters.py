"""Signal smoothing filters for low-jitter cursor tracking."""

import math
import time
from typing import Optional, Tuple


class LowPassFilter:
    """Exponential moving average low-pass filter."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = float(alpha)
        self.y: Optional[float] = None
        self.s: Optional[float] = None

    def reset(self) -> None:
        self.y = None
        self.s = None

    def filter(self, value: float, alpha: Optional[float] = None) -> float:
        if alpha is not None:
            self.alpha = float(alpha)
        if self.y is None or self.s is None:
            self.s = float(value)
        else:
            self.s = self.alpha * float(value) + (1.0 - self.alpha) * self.s
        self.y = float(value)
        return self.s


class OneEuroFilter:
    """Adaptive One-Euro Filter — smooth at low speed, responsive at high speed."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 12.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.last_time: Optional[float] = None

    def reset(self) -> None:
        self.x_filter.reset()
        self.dx_filter.reset()
        self.last_time = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, timestamp: Optional[float] = None) -> float:
        now = time.monotonic() if timestamp is None else float(timestamp)
        if self.last_time is None:
            self.last_time = now
            return self.x_filter.filter(x, 1.0)
        dt = max(now - self.last_time, 1e-6)
        self.last_time = now
        prev_x = self.x_filter.y if self.x_filter.y is not None else x
        dx = (x - prev_x) / dt
        edx = self.dx_filter.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x_filter.filter(x, self._alpha(cutoff, dt))


class OneEuroFilter2D:
    """Synchronized pair of 1D One-Euro Filters."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 12.0, d_cutoff: float = 1.0) -> None:
        self.fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, timestamp: Optional[float] = None) -> Tuple[float, float]:
        return self.fx(x, timestamp), self.fy(y, timestamp)
