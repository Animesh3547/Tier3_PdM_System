"""Layer 1: Deterministic hardware & signal integrity validation gate."""

import numpy as np


class SensorHealthGate:
    """Validates physical sensor signal integrity before downstream DSP or ML."""

    def __init__(self, min_rms: float = 0.01, max_clip_limit: float = 50.0, min_std: float = 1e-6):
        self.min_rms = float(min_rms)
        self.max_clip_limit = float(max_clip_limit)
        self.min_std = float(min_std)

    @classmethod
    def from_config(cls, config: dict) -> "SensorHealthGate":
        """Construct SensorHealthGate aligned with config.json thresholds."""
        return cls(
            min_rms=float(config.get("sensor_min_rms", 0.01)),
            max_clip_limit=float(config.get("sensor_clip_limit", 50.0)),
            min_std=float(config.get("sensor_min_std", 1e-6)),
        )

    def validate_signal(self, raw_signal: np.ndarray) -> tuple[bool, str]:
        """
        Check for empty/NaN/Inf arrays, flatlines, dead sensors, or clipping overload.
        Returns: (is_valid: bool, status_code: str)
        """
        arr = np.asarray(raw_signal, dtype=np.float64)

        # Check 1: Empty or non-finite samples
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return False, "SENSOR_INVALID_OR_NAN"

        # Check 2: Flatline / frozen ADC (checked before RMS/clipping so constant nonzero signals are caught)
        if float(np.std(arr)) < self.min_std:
            if float(np.sqrt(np.mean(arr**2))) < self.min_rms:
                return False, "SENSOR_DEAD_OR_UNGLUED"
            return False, "SENSOR_FLATLINE"

        # Check 3: Dead sensor / disconnected cable (near-zero energy)
        rms = float(np.sqrt(np.mean(arr**2)))
        if rms < self.min_rms:
            return False, "SENSOR_DEAD_OR_UNGLUED"

        # Check 4: Overload / short-circuit clipping
        clip_fraction = float(np.sum(np.abs(arr) >= self.max_clip_limit)) / arr.size
        if clip_fraction > 0.05:
            return False, "SENSOR_CLIPPING"

        return True, "SENSOR_HEALTHY"
