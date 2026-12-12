"""Layer 4: Physics-guided DSP, STFT resonance inspection, and Hilbert envelope attribution."""

from typing import Any

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, find_peaks, hilbert, stft


class KinematicPhysicsEngine:
    """Computes bearing kinematic frequencies, normalized spectra, STFT, and fault attribution."""

    def __init__(
        self,
        sample_rate: int,
        rpm: float,
        bearing_geometry: dict[str, Any],
        resonance_band: list[int] | tuple[int, int],
    ):
        self.fs = int(sample_rate)
        self.shaft_hz = float(rpm) / 60.0
        self.geom = bearing_geometry
        self.resonance_band = [float(resonance_band[0]), float(resonance_band[1])]

        nyq = 0.5 * self.fs
        if not (0 < self.resonance_band[0] < self.resonance_band[1] < nyq):
            raise ValueError(
                f"resonance_band {self.resonance_band} must satisfy 0 < low < high < Nyquist ({nyq} Hz)."
            )

        self._calculate_theoretical_frequencies()
        self.baseline_band_medians: dict[str, float] | None = None

    def _calculate_theoretical_frequencies(self) -> None:
        n = float(self.geom["n_rollers"])
        d = float(self.geom["roller_diameter"])
        D = float(self.geom["pitch_diameter"])
        cos_phi = float(np.cos(np.radians(self.geom["contact_angle"])))
        ratio = (d / D) * cos_phi

        self.bpfo = (n / 2.0) * self.shaft_hz * (1.0 - ratio)
        self.bpfi = (n / 2.0) * self.shaft_hz * (1.0 + ratio)
        self.ftf = 0.5 * self.shaft_hz * (1.0 - ratio)
        self.bsf = (D / (2.0 * d)) * self.shaft_hz * (1.0 - ratio**2)

        self.harmonic_1x = self.shaft_hz
        self.harmonic_2x = self.shaft_hz * 2.0
        self.harmonic_3x = self.shaft_hz * 3.0

    @staticmethod
    def _normalized_rfft(signal: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute Hann-windowed, coherent-gain normalized single-sided amplitude spectrum."""
        arr = np.asarray(signal, dtype=np.float64)
        arr = arr - np.mean(arr)
        n = arr.size
        window = np.hanning(n)
        w_sum = float(np.sum(window))
        yf = (2.0 / w_sum) * np.abs(rfft(arr * window))
        yf[0] *= 0.5
        if n % 2 == 0:
            yf[-1] *= 0.5
        xf = rfftfreq(n, 1.0 / fs)
        return xf, yf

    def _raw_spectrum(self, raw_signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._normalized_rfft(raw_signal, self.fs)

    def _envelope_spectrum(self, raw_signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bandpass filter on resonance_band, Hilbert demodulate, remove DC, and normalize FFT."""
        nyq = 0.5 * self.fs
        lowcut, highcut = self.resonance_band
        b, a = butter(4, [lowcut / nyq, highcut / nyq], btype="band")
        centered = np.asarray(raw_signal, dtype=np.float64) - np.mean(raw_signal)
        filtered_sig = filtfilt(b, a, centered)
        amplitude_envelope = np.abs(hilbert(filtered_sig))
        return self._normalized_rfft(amplitude_envelope, self.fs)

    def compute_stft(
        self,
        raw_signal: np.ndarray,
        nperseg: int = 1024,
        noverlap: int = 512,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute STFT power spectrogram in dB for resonance-band inspection."""
        arr = np.asarray(raw_signal, dtype=np.float64) - np.mean(raw_signal)
        seg = min(nperseg, arr.size)
        ov = min(noverlap, max(0, seg // 2))
        freqs, times, zxx = stft(arr, fs=self.fs, window="hann", nperseg=seg, noverlap=ov)
        power_db = 10.0 * np.log10(np.abs(zxx) ** 2 + 1e-12)
        return freqs, times, power_db

    @staticmethod
    def _band_energy_windows(
        xf: np.ndarray,
        yf: np.ndarray,
        freq_windows: list[tuple[float, float]],
    ) -> float:
        """Sum squared spectral amplitudes within non-overlapping (f0, half_width) windows."""
        energy = 0.0
        for f0, half_w in freq_windows:
            if f0 <= 0 or f0 >= xf[-1]:
                continue
            mask = np.abs(xf - f0) <= half_w
            if np.any(mask):
                energy += float(np.sum(yf[mask] ** 2))
        return energy

    def get_fault_frequency_windows(
        self,
        tolerance_hz: float = 2.5,
        slip_tol_pct: float = 0.02,
        max_tol_hz: float = 3.5,
    ) -> dict[str, list[tuple[float, float]]]:
        """
        Return per-class (center_hz, half_width_hz) windows guaranteed not to overlap
        any distinct bearing fault class's tracked frequency.
        """
        bearing_targets: dict[str, list[float]] = {
            "Outer_Race_BPFO": [self.bpfo, 2.0 * self.bpfo, 3.0 * self.bpfo],
            "Inner_Race_BPFI": [
                self.bpfi,
                2.0 * self.bpfi,
                3.0 * self.bpfi,
                self.bpfi - self.shaft_hz,
                self.bpfi + self.shaft_hz,
            ],
            "Cage_Defect_FTF": [self.ftf, 2.0 * self.ftf],
            "Rolling_Element_BSF": [self.bsf, 2.0 * self.bsf],
        }

        windows: dict[str, list[tuple[float, float]]] = {}
        for cls_name, freqs in bearing_targets.items():
            other_freqs = [
                f for other_cls, other_list in bearing_targets.items() if other_cls != cls_name for f in other_list
            ]
            cls_wins = []
            for f0 in freqs:
                req = min(max(tolerance_hz, slip_tol_pct * f0), max_tol_hz) if slip_tol_pct > 0.0 else min(tolerance_hz, max_tol_hz)
                nearest_gap = min(abs(f0 - f_other) for f_other in other_freqs)
                eff_tol = min(req, 0.45 * nearest_gap)
                cls_wins.append((float(f0), float(eff_tol)))
            windows[cls_name] = cls_wins

        # Shaft harmonics on raw FFT spectrum (kept disjoint from each other)
        for cls_name, f0 in (("Unbalance_1X_RPM", self.harmonic_1x), ("Misalignment_2X_RPM", self.harmonic_2x)):
            req = min(max(tolerance_hz, slip_tol_pct * f0), max_tol_hz) if slip_tol_pct > 0.0 else min(tolerance_hz, max_tol_hz)
            other = self.harmonic_2x if cls_name == "Unbalance_1X_RPM" else self.harmonic_1x
            eff_tol = min(req, 0.45 * abs(f0 - other))
            windows[cls_name] = [(float(f0), float(eff_tol))]

        return windows

    def extract_kinematic_energies(
        self,
        raw_signal: np.ndarray,
        tolerance_hz: float = 2.5,
        slip_tol_pct: float = 0.02,
        max_tol_hz: float = 3.5,
    ) -> dict[str, float]:
        """Extract narrow-band energy around bearing fault harmonics/sidebands and shaft harmonics."""
        env_xf, env_yf = self._envelope_spectrum(raw_signal)
        raw_xf, raw_yf = self._raw_spectrum(raw_signal)
        wins = self.get_fault_frequency_windows(
            tolerance_hz=tolerance_hz, slip_tol_pct=slip_tol_pct, max_tol_hz=max_tol_hz
        )
        return {
            "Outer_Race_BPFO": self._band_energy_windows(env_xf, env_yf, wins["Outer_Race_BPFO"]),
            "Inner_Race_BPFI": self._band_energy_windows(env_xf, env_yf, wins["Inner_Race_BPFI"]),
            "Cage_Defect_FTF": self._band_energy_windows(env_xf, env_yf, wins["Cage_Defect_FTF"]),
            "Rolling_Element_BSF": self._band_energy_windows(env_xf, env_yf, wins["Rolling_Element_BSF"]),
            "Unbalance_1X_RPM": self._band_energy_windows(raw_xf, raw_yf, wins["Unbalance_1X_RPM"]),
            "Misalignment_2X_RPM": self._band_energy_windows(raw_xf, raw_yf, wins["Misalignment_2X_RPM"]),
        }

    def calibrate_baseline(
        self,
        baseline_signals: list[np.ndarray],
        tolerance_hz: float = 2.5,
        slip_tol_pct: float = 0.02,
        max_tol_hz: float = 3.5,
    ) -> dict[str, float]:
        """Record median healthy narrow-band energies for relative fault attribution."""
        energies = [
            self.extract_kinematic_energies(
                sig, tolerance_hz=tolerance_hz, slip_tol_pct=slip_tol_pct, max_tol_hz=max_tol_hz
            )
            for sig in baseline_signals
        ]
        keys = energies[0].keys()
        self.baseline_band_medians = {
            k: max(float(np.median([e[k] for e in energies])), 1e-12) for k in keys
        }
        return self.baseline_band_medians

    def analyze_faults_detailed(
        self,
        raw_signal: np.ndarray,
        tolerance_hz: float = 2.5,
        growth_threshold: float = 3.0,
        slip_tol_pct: float = 0.02,
        max_tol_hz: float = 3.5,
    ) -> dict[str, Any]:
        """
        Compute narrow-band kinematic growth ratios vs. baseline and attribute active faults.
        Falls back to local median/MAD spectral peak detection if baseline is not calibrated.
        """
        energies = self.extract_kinematic_energies(
            raw_signal, tolerance_hz=tolerance_hz, slip_tol_pct=slip_tol_pct, max_tol_hz=max_tol_hz
        )

        if self.baseline_band_medians is not None:
            ratios = {k: float(energies[k] / self.baseline_band_medians[k]) for k in energies}
            bearing_keys = ["Outer_Race_BPFO", "Inner_Race_BPFI", "Cage_Defect_FTF", "Rolling_Element_BSF"]
            max_bearing_ratio = max(ratios[k] for k in bearing_keys)
            # Filter out broadband noise-floor elevation when a single strong fault dominates
            bearing_floor = max(growth_threshold, 0.20 * max_bearing_ratio)

            flags = {}
            for k, r in ratios.items():
                if k in bearing_keys:
                    flags[k] = bool(r >= bearing_floor)
                else:
                    flags[k] = bool(r >= growth_threshold)

            active_bearing = {k: ratios[k] for k in bearing_keys if flags[k]}
            dominant = max(active_bearing, key=active_bearing.get) if active_bearing else None
            if dominant is None:
                active_shaft = {k: ratios[k] for k in ["Unbalance_1X_RPM", "Misalignment_2X_RPM"] if flags[k]}
                dominant = max(active_shaft, key=active_shaft.get) if active_shaft else "None"
            secondary = [k for k, v in flags.items() if v and k != dominant]
            return {
                "fault_flags": flags,
                "growth_ratios": ratios,
                "energies": energies,
                "dominant_fault": dominant,
                "secondary_active_faults": secondary,
            }

        # Fallback peak detection using robust MAD threshold (ignoring < 2 Hz DC bin)
        env_xf, env_yf = self._envelope_spectrum(raw_signal)
        env_ac = env_yf[env_xf >= 2.0]
        env_xf_ac = env_xf[env_xf >= 2.0]
        env_med = float(np.median(env_ac))
        env_mad = float(np.median(np.abs(env_ac - env_med))) * 1.4826 + 1e-12
        env_peaks, _ = find_peaks(env_ac, height=env_med + 5.0 * env_mad)
        env_peak_freqs = env_xf_ac[env_peaks]

        raw_xf, raw_yf = self._raw_spectrum(raw_signal)
        raw_ac = raw_yf[raw_xf >= 2.0]
        raw_xf_ac = raw_xf[raw_xf >= 2.0]
        raw_med = float(np.median(raw_ac))
        raw_mad = float(np.median(np.abs(raw_ac - raw_med))) * 1.4826 + 1e-12
        raw_peaks, _ = find_peaks(raw_ac, height=raw_med + 5.0 * raw_mad)
        raw_peak_freqs = raw_xf_ac[raw_peaks]

        flags = {
            "Outer_Race_BPFO": any(abs(f - self.bpfo) < tolerance_hz for f in env_peak_freqs),
            "Inner_Race_BPFI": any(abs(f - self.bpfi) < tolerance_hz for f in env_peak_freqs),
            "Cage_Defect_FTF": any(abs(f - self.ftf) < tolerance_hz for f in env_peak_freqs),
            "Rolling_Element_BSF": any(abs(f - self.bsf) < tolerance_hz for f in env_peak_freqs),
            "Unbalance_1X_RPM": any(abs(f - self.harmonic_1x) < tolerance_hz for f in raw_peak_freqs),
            "Misalignment_2X_RPM": any(abs(f - self.harmonic_2x) < tolerance_hz for f in raw_peak_freqs),
        }
        dom = next((k for k, v in flags.items() if v), "None")
        return {
            "fault_flags": flags,
            "growth_ratios": {k: 1.0 for k in flags},
            "energies": energies,
            "dominant_fault": dom,
            "secondary_active_faults": [k for k, v in flags.items() if v and k != dom],
        }

    def analyze_faults(self, raw_signal: np.ndarray, tolerance_hz: float = 2.5) -> dict[str, bool]:
        """Return boolean fault attribution flags."""
        return self.analyze_faults_detailed(raw_signal, tolerance_hz=tolerance_hz)["fault_flags"]
