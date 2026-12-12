"""Layer 2: Deterministic PCA (Hotelling's T2 & Q-residual) anomaly detection funnel."""

import os
from typing import Any

import joblib
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.stats import f as f_dist, kurtosis, norm, skew
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


UNIVERSAL_HF_BAND = (2000, 12400)


def resolve_universal_hf_band(sample_rate: int) -> list[int]:
    """Return Nyquist-safe universal HF band ([2000, 12400] Hz at 25.6 kHz), clamped below 0.485 * fs."""
    cap = max(2.0, 0.485 * float(sample_rate))
    high = min(int(UNIVERSAL_HF_BAND[1]), int(cap))
    low = int(UNIVERSAL_HF_BAND[0])
    if low >= high:
        low = max(1, int(0.20 * cap))
    if low >= high:
        low = max(1, high - 1)
    return [low, high]


def compute_pca_feature_contributions(
    z: np.ndarray,
    feature_names: list[str],
    components: np.ndarray,
    eigenvalues: np.ndarray,
    t2_limit: float,
    q_limit: float,
    pca_mean: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute exact non-negative per-feature contributions to Hotelling's T^2
    (via Complete Decomposition Contribution, CDC) and Q-residual (SPE).

    Parameters
    ----------
    z : np.ndarray
        Standardized 1D feature vector of shape (p,).
    feature_names : list[str]
        Ordered feature names of length p matching z.
    components : np.ndarray
        PCA loading matrix of shape (k, p) (rows are unit eigenvectors).
    eigenvalues : np.ndarray
        Retained regularized eigenvalues of length k.
    t2_limit : float
        Upper control limit for Hotelling's T^2.
    q_limit : float
        Upper control limit for Q-residual.
    pca_mean : np.ndarray | None
        Optional centering mean subtracted by sklearn PCA.transform (shape (p,)).
    """
    z_vec = np.asarray(z, dtype=np.float64).ravel()
    if pca_mean is not None:
        z_vec = z_vec - np.asarray(pca_mean, dtype=np.float64).ravel()

    comp = np.asarray(components, dtype=np.float64)  # shape (k, p)
    eigs = np.maximum(np.asarray(eigenvalues, dtype=np.float64).ravel(), 1e-12)
    p_mat = comp.T  # shape (p, k)

    # Exact Q-residual decomposition: e = (I - P P^T) z, c^Q_j = e_j^2
    scores = p_mat.T @ z_vec  # shape (k,)
    z_hat = p_mat @ scores  # shape (p,)
    residual = z_vec - z_hat
    q_contrib_arr = residual**2
    q_total = float(np.sum(q_contrib_arr))

    # Complete Decomposition Contribution (CDC) for T^2:
    # u = P Lambda^(-1/2) P^T z, so ||u||^2 = z^T P Lambda^(-1) P^T z = T^2
    inv_sqrt_eigs = 1.0 / np.sqrt(eigs)
    u_vec = p_mat @ (inv_sqrt_eigs * scores)
    t2_contrib_arr = u_vec**2
    t2_total = float(np.sum(t2_contrib_arr))

    t2_lim_safe = max(float(t2_limit), 1e-12)
    q_lim_safe = max(float(q_limit), 1e-12)

    t2_contrib = {name: float(val) for name, val in zip(feature_names, t2_contrib_arr)}
    q_contrib = {name: float(val) for name, val in zip(feature_names, q_contrib_arr)}
    t2_norm_contrib = {name: float(val / t2_lim_safe) for name, val in zip(feature_names, t2_contrib_arr)}
    q_norm_contrib = {name: float(val / q_lim_safe) for name, val in zip(feature_names, q_contrib_arr)}

    if t2_total <= 1e-12:
        t2_contrib_pct = {name: 0.0 for name in feature_names}
        top_t2_feature = "None"
    else:
        t2_contrib_pct = {name: float((val / t2_total) * 100.0) for name, val in zip(feature_names, t2_contrib_arr)}
        top_t2_feature = max(t2_contrib, key=t2_contrib.get)

    if q_total <= 1e-12:
        q_contrib_pct = {name: 0.0 for name in feature_names}
        top_q_feature = "None"
    else:
        q_contrib_pct = {name: float((val / q_total) * 100.0) for name, val in zip(feature_names, q_contrib_arr)}
        top_q_feature = max(q_contrib, key=q_contrib.get)

    return {
        "t2_contrib": t2_contrib,
        "q_contrib": q_contrib,
        "t2_norm_contrib": t2_norm_contrib,
        "q_norm_contrib": q_norm_contrib,
        "t2_contrib_pct": t2_contrib_pct,
        "q_contrib_pct": q_contrib_pct,
        "top_t2_feature": top_t2_feature,
        "top_q_feature": top_q_feature,
    }


class ScadaAnomalyFunnel:
    """
    Grey-box anomaly funnel using standardized 7D vibration features and
    a PCA (T^2 + Q-residual) model calibrated strictly on healthy baseline data.
    """

    def __init__(
        self,
        sample_rate: int = 25600,
        rpm: float = 2100.0,
        resonance_band: list[int] | tuple[int, int] | None = (8000, 12400),
        alpha: float = 0.01,
        variance_threshold: float = 0.90,
        model_path: str = "models/pca_baseline.pkl",
        band_mode: str = "fixed",
    ):
        self.fs = int(sample_rate)
        self.shaft_hz = float(rpm) / 60.0
        self.band_mode = str(band_mode)
        if self.band_mode == "causal_auto":
            self.resonance_band = resolve_universal_hf_band(self.fs)
        elif self.band_mode == "fixed":
            self.resonance_band = list(resonance_band) if resonance_band else [1000, int(0.48 * self.fs)]
        else:
            raise ValueError(f"Unsupported band_mode '{band_mode}'. Expected 'fixed' or 'causal_auto'.")
        self.alpha = float(alpha)
        self.variance_threshold = float(variance_threshold)
        self.model_path = model_path

        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.n_components_ = 1
        self.eigenvalues_: np.ndarray | None = None
        self.t2_limit: float = 1.0
        self.q_limit: float = 1.0
        self.limit_diagnostics_: dict[str, float] = {}
        self.is_trained = False

    def calculate_dsp_features(self, raw_signal: np.ndarray) -> np.ndarray:
        """Extract normalized, length-invariant 7D time/frequency-domain condition indicators."""
        arr = np.asarray(raw_signal, dtype=np.float64)
        centered = arr - np.mean(arr)

        # 1. Time-domain indicators
        rms = float(np.sqrt(np.mean(centered**2)))
        kurt = float(kurtosis(centered, fisher=False)) if rms > 1e-12 else 3.0
        peak = float(np.max(np.abs(centered)))
        crest_factor = peak / rms if rms > 1e-12 else 0.0
        signal_skew = float(skew(centered)) if rms > 1e-12 else 0.0

        # 2. Normalized single-sided Hann-windowed FFT
        n = centered.size
        window = np.hanning(n)
        w_sum = float(np.sum(window))
        yf = (2.0 / w_sum) * np.abs(rfft(centered * window))
        yf[0] *= 0.5
        if n % 2 == 0:
            yf[-1] *= 0.5
        xf = rfftfreq(n, 1.0 / self.fs)

        # 3. Shaft harmonic amplitudes (peak within ±2.5 Hz tolerance)
        m_1x = np.abs(xf - self.shaft_hz) <= 2.5
        m_2x = np.abs(xf - (2.0 * self.shaft_hz)) <= 2.5
        amp_1x = float(np.max(yf[m_1x])) if np.any(m_1x) else 0.0
        amp_2x = float(np.max(yf[m_2x])) if np.any(m_2x) else 0.0

        # 4. High-frequency resonance-band RMS energy (Parseval band RMS)
        low_hz, high_hz = float(self.resonance_band[0]), float(self.resonance_band[1])
        hf_mask = (xf >= low_hz) & (xf <= high_hz)
        # Convert coherent-gain single-sided amplitudes to band RMS
        hf_band_rms = float(np.sqrt(0.5 * np.sum(yf[hf_mask] ** 2))) if np.any(hf_mask) else 0.0

        return np.array([rms, kurt, crest_factor, signal_skew, amp_1x, amp_2x, hf_band_rms], dtype=np.float64)

    def _fit_pca_limits(self, z_train: np.ndarray) -> None:
        """Fit PCA and compute 99% (alpha=0.01) Hotelling T^2 and Jackson-Mudholkar Q limits."""
        n_samples, n_features = z_train.shape
        if n_samples < 4:
            raise ValueError("Need at least 4 healthy baseline blocks to fit PCA statistical limits.")

        full_pca = PCA(n_components=min(n_samples - 1, n_features))
        full_pca.fit(z_train)

        cum_var = np.cumsum(full_pca.explained_variance_ratio_)
        k = int(np.searchsorted(cum_var, self.variance_threshold) + 1)
        # Keep k well-conditioned relative to n_samples and leave >=1 residual dim for Q
        max_k = max(1, min(n_features - 1, n_samples // 3))
        k = max(1, min(k, max_k))

        self.n_components_ = k
        self.pca = PCA(n_components=k)
        scores = self.pca.fit_transform(z_train)

        # Regularize eigenvalues to avoid near-zero variance blowups on small baselines
        self.eigenvalues_ = np.maximum(self.pca.explained_variance_, 1e-4)

        # Hotelling T^2 F-distribution 99% upper control limit
        denom = max(1, n_samples - k)
        f_crit = float(f_dist.ppf(1.0 - self.alpha, k, denom))
        t2_theoretical = (k * (n_samples - 1) * (n_samples + 1) / (n_samples * denom)) * f_crit

        # Residual eigenvalues for Jackson-Mudholkar Q-limit
        res_eigs = np.maximum(full_pca.explained_variance_[k:], 1e-6)
        theta1 = float(np.sum(res_eigs))
        theta2 = float(np.sum(res_eigs**2))
        theta3 = float(np.sum(res_eigs**3))

        if theta1 > 1e-12 and theta2 > 1e-12:
            h0 = 1.0 - (2.0 * theta1 * theta3) / (3.0 * theta2**2)
            h0 = float(np.clip(h0, 0.05, 1.0))
            c_alpha = float(norm.ppf(1.0 - self.alpha))
            inside = 1.0 + (c_alpha * np.sqrt(2.0 * theta2 * h0**2)) / theta1 + (
                theta2 * h0 * (h0 - 1.0)
            ) / (theta1**2)
            q_theoretical = theta1 * (max(inside, 1e-6) ** (1.0 / h0))
        else:
            q_theoretical = 1.0

        # Guard against overly tight empirical outliers on non-Gaussian real vibrations
        t2_train = np.sum((scores**2) / self.eigenvalues_, axis=1)
        z_hat = self.pca.inverse_transform(scores)
        q_train = np.sum((z_train - z_hat) ** 2, axis=1)

        t2_emp = float(np.mean(t2_train) + 3.0 * np.std(t2_train))
        q_emp = float(np.mean(q_train) + 3.0 * np.std(q_train))

        self.t2_limit = max(float(t2_theoretical), t2_emp, 1e-3)
        self.q_limit = max(float(q_theoretical), q_emp, 1e-3)
        self.limit_diagnostics_ = {
            "t2_theoretical": float(t2_theoretical),
            "q_theoretical": float(q_theoretical),
            "t2_emp_3sigma": t2_emp,
            "q_emp_3sigma": q_emp,
            "t2_emp_p99": float(np.percentile(t2_train, 99.0)),
            "q_emp_p99": float(np.percentile(q_train, 99.0)),
            "t2_emp_p95": float(np.percentile(t2_train, 95.0)),
            "q_emp_p95": float(np.percentile(q_train, 95.0)),
        }

    def authorize_manual_training(self, baseline_signals: list[np.ndarray]) -> dict[str, Any]:
        """Train scaler + PCA (T^2 & Q) strictly on engineer-verified healthy signals."""
        feature_matrix = np.vstack([self.calculate_dsp_features(sig) for sig in baseline_signals])
        z_train = self.scaler.fit_transform(feature_matrix)
        # Prevent zero-variance division
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 1e-9)
        z_train = (feature_matrix - self.scaler.mean_) / self.scaler.scale_

        self._fit_pca_limits(z_train)
        self.is_trained = True

        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        payload = {
            "scaler": self.scaler,
            "pca": self.pca,
            "n_components_": self.n_components_,
            "eigenvalues_": self.eigenvalues_,
            "t2_limit": self.t2_limit,
            "q_limit": self.q_limit,
            "fs": self.fs,
            "shaft_hz": self.shaft_hz,
            "band_mode": self.band_mode,
            "resonance_band": self.resonance_band,
            "alpha": self.alpha,
        }
        joblib.dump(payload, self.model_path)
        return {
            "n_components": self.n_components_,
            "t2_limit": self.t2_limit,
            "q_limit": self.q_limit,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "pca_mean": self.pca.mean_.tolist(),
            "pca_components": self.pca.components_.tolist(),
            "pca_eigenvalues": self.eigenvalues_.tolist(),
            "limit_diagnostics": self.limit_diagnostics_,
        }

    def load_baseline(self) -> None:
        """Load persisted PCA baseline state from disk."""
        if not os.path.exists(self.model_path):
            raise RuntimeError("CRITICAL: No baseline model found. System halted to prevent unmonitored training.")
        payload = joblib.load(self.model_path)
        self.scaler = payload["scaler"]
        self.pca = payload["pca"]
        self.n_components_ = payload["n_components_"]
        self.eigenvalues_ = payload["eigenvalues_"]
        self.t2_limit = float(payload["t2_limit"])
        self.q_limit = float(payload["q_limit"])
        self.is_trained = True

    def score_frame(self, raw_signal: np.ndarray) -> dict[str, Any]:
        """Evaluate a signal block and return T^2, Q-residual, normalized ratios, and anomaly flag."""
        if not self.is_trained or self.pca is None or self.eigenvalues_ is None:
            raise RuntimeError("Model locked. Train or load baseline first.")

        feat = self.calculate_dsp_features(raw_signal)
        z = (feat - self.scaler.mean_) / self.scaler.scale_
        z_2d = z.reshape(1, -1)

        scores = self.pca.transform(z_2d)
        z_hat = self.pca.inverse_transform(scores)

        t2 = float(np.sum((scores[0] ** 2) / self.eigenvalues_))
        q = float(np.sum((z - z_hat[0]) ** 2))

        t2_norm = t2 / self.t2_limit
        q_norm = q / self.q_limit
        composite_stat = float(np.sqrt(0.5 * (t2_norm**2 + q_norm**2)))
        is_anomalous = bool(t2 > self.t2_limit or q > self.q_limit)

        return {
            "is_anomalous": is_anomalous,
            "features": feat,
            "z": z,
            "t2": t2,
            "t2_limit": self.t2_limit,
            "q": q,
            "q_limit": self.q_limit,
            "t2_norm": t2_norm,
            "q_norm": q_norm,
            "composite_stat": composite_stat,
        }

    def monitor_stream(self, raw_signal: np.ndarray) -> tuple[bool, np.ndarray]:
        """Compatibility wrapper returning (is_anomalous, 7D feature vector)."""
        scored = self.score_frame(raw_signal)
        return scored["is_anomalous"], scored["features"]
