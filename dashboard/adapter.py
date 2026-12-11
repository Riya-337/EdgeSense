"""Server-side ML artifact loader, real-model adapter, spectrum builder, and simulated presets.

Reproduces the NLN-EMP training pipeline directly from edgesense_ml/features.py,
edgesense_ml/stream_nln_emp.py, and edgesense_ml/train_real.py without reimplementing formulas.
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "edgesense_ml"
CLOUD_DIR = REPO_ROOT / "edgecloud"

for _dir in (str(ML_DIR), str(CLOUD_DIR)):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import features as ml_features  # noqa: E402
import stream_nln_emp as nln_stream  # noqa: E402
import train_real as ml_train_real  # noqa: E402
import decision_engine as edge_engine  # noqa: E402

FS = ml_features.FS
WINDOW = ml_features.WINDOW
FEATURE_NAMES = list(ml_features.FEATURE_NAMES)
VIB15 = list(nln_stream.VIB15)
PER_CH_FEATURES = [f"ch{k}_{n}" for k in range(1, 6) for n in VIB15]
REAL_FEATURES_ORDER = FEATURE_NAMES + PER_CH_FEATURES

EMERGENCY_VIB_THRESHOLD = float(edge_engine.EMERGENCY_VIB_THRESHOLD)
MAX_LATENCY_THRESHOLD_MS = float(edge_engine.MAX_LATENCY_THRESHOLD_MS)

SETUP_MAP = {
    "motor 2": "Motor-2",
    "motor-2": "Motor-2",
    "motor 4": "Motor-4",
    "motor-4": "Motor-4",
}

NOMINAL_F0_TO_SPEED = (
    (25.0, "50"),
    (35.0, "70"),
    (37.5, "75"),
    (50.0, "100"),
)


def normalize_setup(setup: str | None) -> str:
    """Validate and map setup string to NLN-EMP baseline key ('Motor-2' or 'Motor-4')."""
    if not setup or not isinstance(setup, str):
        raise ValueError("setup is required for the real model ('motor 2' or 'motor 4').")
    key = SETUP_MAP.get(setup.strip().lower())
    if not key:
        raise ValueError(f"Unknown setup {setup!r}; expected 'motor 2' or 'motor 4'.")
    return key


def infer_speed_from_f0(f0: float) -> str:
    """Map supply frequency f0 (Hz) to nominal NLN-EMP speed percentage string."""
    best_speed = None
    best_diff = 999.0
    for nom_f0, spd in NOMINAL_F0_TO_SPEED:
        diff = abs(f0 - nom_f0)
        if diff < best_diff:
            best_diff = diff
            best_speed = spd
    if best_speed is not None and best_diff <= 1.5:
        return best_speed
    return str(round(f0 / 50.0 * 100))


def _load_joblib_with_warnings(path: Path) -> tuple[dict[str, Any] | None, list[str], str | None]:
    if not path.is_file():
        return None, [], "model not available"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(path)
        msgs = sorted({str(w.message).splitlines()[0] for w in caught})
        return bundle, msgs, None
    except Exception as exc:
        return None, [], f"failed to load model: {exc}"


def _compute_synthetic_healthy_baseline(csv_path: Path) -> dict[str, tuple[float, float]] | None:
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        return None
    labels = pd.to_numeric(df["label"], errors="coerce")
    healthy = df.loc[labels == 0]
    if healthy.empty:
        return None
    out: dict[str, tuple[float, float]] = {}
    for col in FEATURE_NAMES:
        if col not in healthy.columns:
            continue
        values = pd.to_numeric(healthy[col], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        med = float(values.median())
        iqr = float(values.quantile(0.75) - values.quantile(0.25))
        if not math.isfinite(med) or not math.isfinite(iqr):
            continue
        out[col] = (med, iqr)
    return out or None


class ArtifactStore:
    """Holds server-side models and derived baseline statistics (never exposed directly)."""

    def __init__(self) -> None:
        self.sim_bundle, self.sim_warnings, self.sim_error = _load_joblib_with_warnings(
            ML_DIR / "model.joblib"
        )
        self.real_bundle, self.real_warnings, self.real_error = _load_joblib_with_warnings(
            ML_DIR / "model_real.joblib"
        )
        if self.real_bundle is not None:
            self._verify_real_bundle()
        self.sim_healthy_baseline = _compute_synthetic_healthy_baseline(
            ML_DIR / "simulated_features.csv"
        )

    def _verify_real_bundle(self) -> None:
        b = self.real_bundle
        assert b is not None
        feats = list(b.get("features", []))
        if len(feats) != 96 or feats != REAL_FEATURES_ORDER:
            self.real_bundle = None
            self.real_error = f"model_real.joblib feature mismatch (got {len(feats)})"
            return
        if "baseline" not in b or "scale_free" not in b:
            self.real_bundle = None
            self.real_error = "model_real.joblib missing baseline or scale_free"

    def available_baselines(self) -> list[list[str]]:
        if not self.real_bundle:
            return []
        return [list(k) for k in sorted(self.real_bundle["baseline"].keys())]


ARTIFACTS = ArtifactStore()


def validate_signals(vib: Any, elec: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate 5-ch vibration and 6-ch electrical arrays (>= 20000 finite samples)."""
    try:
        v = np.asarray(vib, dtype=float)
        e = np.asarray(elec, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Signals must be numeric arrays: {exc}") from exc

    if v.ndim != 2 or v.shape[0] != 5:
        raise ValueError(f"vib must have shape (5, >=20000); got {v.shape}")
    if e.ndim != 2 or e.shape[0] != 6:
        raise ValueError(f"elec must have shape (6, >=20000); got {e.shape}")
    if v.shape[1] < WINDOW or e.shape[1] < WINDOW:
        raise ValueError(
            f"Need at least {WINDOW} samples (1 s at {FS} Hz); got vib={v.shape[1]}, elec={e.shape[1]}"
        )
    if v.shape[1] != e.shape[1]:
        raise ValueError(
            f"vib and elec sample lengths must match; got vib={v.shape[1]}, elec={e.shape[1]}"
        )
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(e)):
        raise ValueError("Signals must contain only finite values (no NaN or Inf).")
    return v, e


def _z_score(val: float, med: float, iqr: float) -> float:
    denom = iqr if iqr > 0 else (abs(med) + 1e-12)
    return float((val - med) / denom)


def build_real_window_features(
    vib_win: np.ndarray,
    elec_win: np.ndarray,
    setup_key: str,
    speed_override: str | None = None,
) -> tuple[dict[str, float], pd.DataFrame, float, str]:
    """Reproduce stream_nln_emp.process() + features._electrical/_vib_channel for one 1s window.

    Returns (raw_features_dict, raw_df_with_setup_speed, shaft_hz, speed_str).
    """
    elec_chans = {i + 1: elec_win[i : i + 1, :].T for i in range(6)}
    elec_rows = nln_stream.process("Electric", setup_key, "0", "live", elec_chans, {})
    if not elec_rows:
        raise ValueError("Failed to extract electrical features from 1 s window.")
    _, _, _, _, _, f0, *el_vals = elec_rows[0]
    f0 = float(f0)

    speed_str = (
        speed_override.strip().rstrip("%")
        if isinstance(speed_override, str) and speed_override.strip()
        else infer_speed_from_f0(f0)
    )

    vib_chans = {i + 1: vib_win[i : i + 1, :].T for i in range(5)}
    f0s = {(setup_key, speed_str, "live"): f0}
    vib_rows = nln_stream.process("Vibration", setup_key, speed_str, "live", vib_chans, f0s)
    if not vib_rows:
        raise ValueError("Failed to extract vibration features from 1 s window.")
    row_v = vib_rows[0]
    fr = float(row_v[5])
    vib_mean_15 = [float(x) for x in row_v[6 : 6 + 15]]
    per_ch_75 = [float(x) for x in row_v[6 + 15 : 6 + 15 + 75]]

    # Assemble 96 features in exact FEATURE_NAMES + PER_CH_FEATURES order
    raw_vals = vib_mean_15[:10] + [float(x) for x in el_vals] + [fr] + vib_mean_15[10:15] + per_ch_75
    raw_dict = {name: float(val) for name, val in zip(REAL_FEATURES_ORDER, raw_vals)}

    df = pd.DataFrame([{**raw_dict, "setup": setup_key, "speed": speed_str}])
    return raw_dict, df, fr, speed_str


def predict_synthetic(vib_win: np.ndarray, elec_win: np.ndarray) -> dict[str, Any]:
    """Run simulated-trained model.joblib on one 1 s window (20,000 samples)."""
    if ARTIFACTS.sim_bundle is None:
        raise RuntimeError(ARTIFACTS.sim_error or "model not available")

    t0 = time.perf_counter()
    cur = elec_win[:3]
    volt = elec_win[3:6]
    vals = ml_features.window_features(vib_win, cur, volt, extended=True, pole_pairs=1)
    feat_dict = {name: float(v) for name, v in zip(FEATURE_NAMES, vals)}
    model = ARTIFACTS.sim_bundle["model"]
    cols = list(ARTIFACTS.sim_bundle["features"])
    x_df = pd.DataFrame([feat_dict], columns=cols)
    proba = model.predict_proba(x_df[cols])[0]
    anomaly_idx = list(model.classes_).index(1)
    conf = float(proba[anomaly_idx])
    inf_ms = (time.perf_counter() - t0) * 1000.0

    z_scores: dict[str, float] = {}
    if ARTIFACTS.sim_healthy_baseline:
        for col in cols:
            if col not in ARTIFACTS.sim_healthy_baseline or col not in feat_dict:
                continue
            med, iqr = ARTIFACTS.sim_healthy_baseline[col]
            z_scores[col] = round(_z_score(feat_dict[col], med, iqr), 4)

    return {
        "model": "synthetic",
        "anomaly": bool(conf >= 0.5),
        "confidence": round(conf, 4),
        "shaft_hz": round(feat_dict["shaft_hz"], 4),
        "features": {k: round(v, 6) for k, v in feat_dict.items()},
        "z_scores": z_scores,
        "z_baseline_label": "baseline: SIMULATED healthy windows",
        "data_tag": "SIMULATED",
        "baseline_used": False,
        "inference_time_ms": round(inf_ms, 2),
    }


def predict_real(
    vib_win: np.ndarray,
    elec_win: np.ndarray,
    setup: str | None,
    speed_override: str | None = None,
) -> dict[str, Any]:
    """Run NLN-EMP model_real.joblib on one 1 s window using exact training adapter."""
    if ARTIFACTS.real_bundle is None:
        raise RuntimeError(ARTIFACTS.real_error or "model not available")

    setup_key = normalize_setup(setup)
    t0 = time.perf_counter()
    raw_dict, df_raw, fr, speed_str = build_real_window_features(
        vib_win, elec_win, setup_key, speed_override=speed_override
    )

    baseline = ARTIFACTS.real_bundle["baseline"]
    op_key = (setup_key, speed_str)
    if op_key not in baseline:
        raise KeyError(
            f"No baseline entry in model_real.joblib for operating point ({setup_key}, {speed_str})."
        )

    cols = list(ARTIFACTS.real_bundle["features"])
    scale_free = set(ARTIFACTS.real_bundle.get("scale_free", []))
    norm_cols = [c for c in cols if c not in scale_free]
    df_norm = ml_train_real.apply_baseline(df_raw, norm_cols, baseline)

    model = ARTIFACTS.real_bundle["model"]
    proba = model.predict_proba(df_norm[cols])[0]
    anomaly_idx = list(model.classes_).index(1)
    conf = float(proba[anomaly_idx])
    inf_ms = (time.perf_counter() - t0) * 1000.0

    z_scores = {c: round(float(df_norm.iloc[0][c]), 4) for c in cols}

    return {
        "model": "real",
        "anomaly": bool(conf >= 0.5),
        "confidence": round(conf, 4),
        "shaft_hz": round(fr, 4),
        "features": {k: round(v, 6) for k, v in raw_dict.items()},
        "z_scores": z_scores,
        "z_baseline_label": f"baseline: real, operating point {setup_key}/{speed_str}, in-sample",
        "operating_point": {"setup": setup_key, "speed": speed_str},
        "data_tag": "REAL (in-sample for model_real)",
        "baseline_used": True,
        "inference_time_ms": round(inf_ms, 2),
    }


def compute_spectrum_payload(
    vib_win: np.ndarray,
    elec_win: np.ndarray,
    setup: str | None = None,
    channel: int | None = None,
) -> dict[str, Any]:
    """Compute decimated time waveform and PSD spectrum with shaft/bearing textbook markers."""
    if channel is not None:
        if not (0 <= channel < 5):
            raise ValueError(f"channel must be 0..4, got {channel}")
        sig = vib_win[channel]
        channel_label = f"ch{channel + 1}"
    else:
        sig = vib_win.mean(axis=0)
        channel_label = "mean(ch1..ch5)"

    # Decimate 20,000 -> 1,000 points for smooth UI display
    step = 20
    t_vals = [round(i * step / FS, 4) for i in range(0, WINDOW, step)]
    w_vals = [round(float(x), 5) for x in sig[::step]]

    freqs, psd = ml_features._psd(sig, FS)
    # Limit display to 0..2000 Hz (captures 1x, 2x, BPFO, BPFI and low/mid resonances)
    mask = freqs <= 2000.0
    f_sub = freqs[mask]
    p_sub = psd[mask]
    # Downsample 2 Hz bins (step 2) so JSON stays compact (~1001 points)
    f_list = [round(float(x), 2) for x in f_sub[::2]]
    p_list = [round(float(x), 4) for x in p_sub[::2]]

    _, f0 = ml_features._electrical(elec_win[:3], elec_win[3:6])
    f0 = float(f0)

    if setup:
        setup_key = normalize_setup(setup)
        fr = float(nln_stream.SHAFT_PER_F0[setup_key] * f0)
        shaft_source = f"SHAFT_PER_F0['{setup_key}'] * f0"
    else:
        fr = float(ml_features.shaft_hz(f0, pole_pairs=1))
        shaft_source = "features.shaft_hz(f0, pole_pairs=1)"

    markers = [
        {"label": "1x shaft_hz", "freq_hz": round(fr, 2), "kind": "shaft"},
        {"label": "2x shaft_hz", "freq_hz": round(2.0 * fr, 2), "kind": "shaft"},
        {
            "label": f"BPFO ({ml_features.BPFO_RATIO}x, textbook assumption)",
            "freq_hz": round(ml_features.BPFO_RATIO * fr, 2),
            "kind": "bearing_assumption",
        },
        {
            "label": f"BPFI ({ml_features.BPFI_RATIO}x, textbook assumption)",
            "freq_hz": round(ml_features.BPFI_RATIO * fr, 2),
            "kind": "bearing_assumption",
        },
    ]

    return {
        "channel": channel_label,
        "fs_hz": FS,
        "f0_hz": round(f0, 2),
        "shaft_hz": round(fr, 3),
        "shaft_source": shaft_source,
        "waveform": {"time_s": t_vals, "amplitude_g": w_vals},
        "spectrum": {"freq_hz": f_list, "power": p_list},
        "markers": markers,
        "markers_note": "BPFO (3.05x) and BPFI (4.95x) are textbook assumptions; real bearings differ.",
    }


def parse_uploaded_csv_windows(csv_text: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Parse uploaded CSV (time + 5 accel + 3 current + 3 voltage = 12 cols) into 1s windows."""
    import io

    df = pd.read_csv(io.StringIO(csv_text))
    if df.shape[1] != 12:
        raise ValueError(
            f"Expected 12 columns (time + 5 accel + 3 current + 3 voltage); found {df.shape[1]}"
        )
    # Drop the time column as required
    arr = df.iloc[:, 1:].to_numpy(dtype=float).T  # (11, N)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Uploaded CSV contains NaN or infinite values.")
    if arr.shape[1] < WINDOW:
        raise ValueError(
            f"Uploaded CSV must have at least {WINDOW} rows (1 s at {FS} Hz); found {arr.shape[1]}"
        )
    vib_wins = ml_features.split_windows(arr[:5])
    elec_wins = ml_features.split_windows(arr[5:11])
    return vib_wins, elec_wins


# ---------------------------------------------------------------------------
# Deterministic SIMULATED presets (for Compare, Live Monitor, Spectrum)
# ---------------------------------------------------------------------------
SIMULATED_PRESETS: dict[str, dict[str, Any]] = {
    "healthy_motor2_100": {
        "name": "SIMULATED: Healthy Motor-2 (100% / 50 Hz)",
        "setup": "motor 2",
        "n_windows": 6,
        "mode": "healthy",
        "data_tag": "SIMULATED",
    },
    "unbalance_motor2_100": {
        "name": "SIMULATED: Unbalance Fault Motor-2 (100% / 50 Hz)",
        "setup": "motor 2",
        "n_windows": 6,
        "mode": "unbalance",
        "data_tag": "SIMULATED",
    },
    "escalating_emergency_motor2": {
        "name": "SIMULATED: Escalating Fault -> Emergency Peak >= 9.0 g (Motor-2)",
        "setup": "motor 2",
        "n_windows": 10,
        "mode": "escalating",
        "data_tag": "SIMULATED",
    },
    "bearing_motor4_70": {
        "name": "SIMULATED: Bearing Impact Motor-4 (70% / 35 Hz)",
        "setup": "motor 4",
        "n_windows": 6,
        "mode": "bearing",
        "data_tag": "SIMULATED",
    },
}


def generate_preset_windows(preset_id: str) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """Generate deterministic 20 kHz synthetic preset windows (5x20000 vib, 6x20000 elec)."""
    if preset_id not in SIMULATED_PRESETS:
        raise ValueError(f"Unknown preset {preset_id!r}")
    cfg = SIMULATED_PRESETS[preset_id]
    setup = cfg["setup"]
    mode = cfg["mode"]
    n_win = int(cfg["n_windows"])

    t = np.arange(WINDOW) / FS
    fl = 35.0 if setup == "motor 4" else 50.0
    fr = (0.986 * fl) if setup == "motor 4" else (0.987 / 2.0 * fl)

    vib_list: list[np.ndarray] = []
    elec_list: list[np.ndarray] = []

    for idx in range(n_win):
        rng = np.random.default_rng(10_000 + idx)
        if mode == "healthy":
            vib_amp, high_amp, thd_mult, spike = 0.04, 0.0, 0.7, 0.0
        elif mode == "unbalance":
            vib_amp, high_amp, thd_mult, spike = 0.45, 0.04, 2.5, 0.0
        elif mode == "bearing":
            vib_amp, high_amp, thd_mult, spike = 0.12, 0.35, 1.8, 0.0
        else:  # escalating
            if idx < 3:
                vib_amp, high_amp, thd_mult, spike = 0.04, 0.0, 0.7, 0.0
            elif idx < 7:
                vib_amp, high_amp, thd_mult, spike = 0.40, 0.12, 2.8, 0.0
            else:
                vib_amp, high_amp, thd_mult, spike = 0.65, 0.30, 3.6, 10.5

        base_vib = vib_amp * np.sin(2 * np.pi * fr * t) + 0.015 * np.sin(2 * np.pi * 5 * fr * t)
        if high_amp > 0:
            base_vib = base_vib + high_amp * np.sin(2 * np.pi * 1650.0 * t)
        vib = np.stack([
            base_vib + 0.04 * rng.standard_normal(WINDOW)
            for _ in range(5)
        ])
        if spike > 0:
            vib[0, 5000] = spike
            vib[1, 5002] = -spike

        amp_i = 7.0 if setup == "motor 2" else 5.5
        cur = np.empty((3, WINDOW))
        volt = np.empty((3, WINDOW))
        for k in range(3):
            ph = -k * 2.0 * math.pi / 3.0
            cur[k] = (
                amp_i * np.sin(2 * np.pi * fl * t + ph)
                + (0.01 * thd_mult * amp_i) * np.sin(2 * np.pi * 5 * fl * t + 5 * ph)
                + (0.006 * thd_mult * amp_i) * np.sin(2 * np.pi * 7 * fl * t + 7 * ph)
                + 0.04 * rng.standard_normal(WINDOW)
            )
            volt[k] = 325.0 * np.sin(2 * np.pi * fl * t + ph) + 1.0 * rng.standard_normal(WINDOW)
        vib_list.append(vib)
        elec_list.append(np.vstack([cur, volt]))

    return vib_list, elec_list, setup
