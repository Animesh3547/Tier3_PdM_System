"""Layer 5: Smoothed Statistical Health Index (0-100%) and degradation trend tracking."""

from collections import deque
import numpy as np


class PrognosticHealthTracker:
    """
    Converts normalized multivariate PCA statistics (T^2 / Q) into a smooth,
    non-saturating 0-100% Health Index and tracks degradation trend direction.
    """

    def __init__(self, history_capacity: int = 50, ewma_alpha: float = 0.35, decay_rate: float = 0.35):
        self.history: deque[float] = deque(maxlen=int(history_capacity))
        self.hi_history: deque[float] = deque(maxlen=int(history_capacity))
        self.ewma_alpha = float(ewma_alpha)
        self.decay_rate = float(decay_rate)
        self._smoothed_stat: float | None = None
        self.baseline_norm: float | None = None

    def calibrate_baseline(self, baseline_features: np.ndarray) -> None:
        """Retained for interface compatibility; statistical scaling uses normalized T^2/Q."""
        arr = np.asarray(baseline_features, dtype=np.float64)
        self.baseline_norm = float(np.linalg.norm(arr))

    def _stat_to_health(self, stat: float) -> float:
        """
        Map normalized statistical distance (1.0 = 99% control limit) to 0-100% Health Index.
        - stat <= 1.0 -> 90-100% (healthy operating envelope)
        - stat > 1.0  -> smooth power-law decay that preserves slope up to severe failure
        """
        if stat <= 1.0:
            hi = 100.0 - 10.0 * max(0.0, stat)
        else:
            hi = 90.0 * float(np.exp(-self.decay_rate * np.log1p(stat - 1.0)))
        return float(np.clip(hi, 0.0, 100.0))

    def update_from_stat(self, composite_stat: float) -> tuple[float, str]:
        """Update EWMA statistical Health Index and return (health_score, trend_status)."""
        stat = max(0.0, float(composite_stat))
        if self._smoothed_stat is None:
            self._smoothed_stat = stat
        else:
            self._smoothed_stat = self.ewma_alpha * stat + (1.0 - self.ewma_alpha) * self._smoothed_stat

        health_score = self._stat_to_health(self._smoothed_stat)
        self.history.append(self._smoothed_stat)
        self.hi_history.append(health_score)

        if len(self.hi_history) < 10:
            return round(health_score, 1), "STABLE (GATHERING DATA)"

        recent_hi = float(np.mean(list(self.hi_history)[-5:]))
        older_hi = float(np.mean(list(self.hi_history)[:5]))
        delta_hi = recent_hi - older_hi

        if delta_hi < -2.5:
            trend_status = "DEGRADING"
        elif delta_hi > 2.5:
            trend_status = "RECOVERING"
        else:
            trend_status = "STABLE"

        return round(health_score, 1), trend_status

    def update(self, current_features: np.ndarray) -> tuple[float, str]:
        """Compatibility fallback if called with raw feature vector directly."""
        if self.baseline_norm is None or self.baseline_norm == 0.0:
            return 100.0, "AWAITING_BASELINE"
        cur_norm = float(np.linalg.norm(current_features))
        ratio = abs(cur_norm - self.baseline_norm) / self.baseline_norm
        return self.update_from_stat(ratio)
