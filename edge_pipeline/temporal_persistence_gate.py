"""Layer 3: Deterministic temporal persistence gate with hysteresis and cold-start support."""

from collections import deque


class AlarmPersistenceGate:
    """
    Suppresses transient single-frame shocks using a sliding window M-of-N rule
    with hysteresis so confirmed faults do not chatter off on single borderline frames.
    """

    def __init__(
        self,
        window_size: int = 5,
        trigger_threshold: int = 3,
        clear_threshold: int | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if not (1 <= trigger_threshold <= window_size):
            raise ValueError("trigger_threshold must satisfy 1 <= trigger_threshold <= window_size.")

        self.window_size = int(window_size)
        self.trigger_threshold = int(trigger_threshold)
        self.clear_threshold = (
            int(clear_threshold) if clear_threshold is not None else max(0, self.trigger_threshold - 2)
        )
        self.state_queue: deque[int] = deque(maxlen=self.window_size)
        self.alarm_active = False

    def reset(self) -> None:
        """Clear persistence state (e.g., after sustained sensor dropout)."""
        self.state_queue.clear()
        self.alarm_active = False

    def update_state(self, is_anomalous: bool) -> bool:
        """
        Update sliding window and return latched persistence alarm state.
        Supports cold-start triggering once >= trigger_threshold frames arrive.
        """
        self.state_queue.append(1 if is_anomalous else 0)
        count = sum(self.state_queue)

        if not self.alarm_active:
            if count >= self.trigger_threshold:
                self.alarm_active = True
        else:
            if count <= self.clear_threshold:
                self.alarm_active = False

        return self.alarm_active
