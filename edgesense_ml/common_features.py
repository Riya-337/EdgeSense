"""Features shared by ALL data sources, so models trained on one source can be tested on another.

CORE (14, vibration): computed on a 1 s window resampled to 2 kHz (the lowest vibration rate among the sources: Mendeley),
so only 0-1 kHz content is used. Channels are reduced to their mean feature value, as in features.py.
PROCESS (8): summary of slow process signals (pressure, flow, temperature, motor power/current) over one window.

Amplitude features depend on sensor, units and mounting, so every source is normalised against its OWN healthy data
(`normalise_by_healthy`): this is the commissioning step a real deployment would do on each new pump.
"""
import numpy as np
from scipy import signal, stats

CORE_FS = 2000
CORE_FEATURES = ["core_rms", "core_peak", "core_p2p", "core_crest", "core_kurtosis", "core_skew", "core_shape",
                 "core_impulse", "core_band_0_200", "core_band_200_500", "core_band_500_1000", "core_centroid",
                 "core_entropy", "core_dom_freq"]
PROCESS_FEATURES = ["proc_pressure_mean", "proc_pressure_std", "proc_flow_mean", "proc_flow_std",
                    "proc_temp_mean", "proc_temp_slope", "proc_power_mean", "proc_power_std",
                    # residuals against the pump curve fitted on the machine's healthy runs (head and torque vs speed and
                    # flow, affinity-law terms n^2, n*Q, Q^2): only sources that log speed + flow + head + torque
                    "proc_head_resid_mean", "proc_head_resid_std", "proc_torque_resid_mean", "proc_torque_resid_std"]


def fit_pump_curve(speed, flow, y):
    """Least-squares y ~ a*n^2 + b*n*Q + c*Q^2 + d on healthy data -> coefficients for pump_curve_residual."""
    return np.linalg.lstsq(_curve_terms(speed, flow), y, rcond=None)[0]


def pump_curve_residual(coef, speed, flow, y):
    return y - _curve_terms(speed, flow) @ coef


def _curve_terms(n, q):
    n, q = np.asarray(n, float), np.asarray(q, float)
    return np.c_[n * n, n * q, q * q, np.ones(len(n))]
SCALE_FREE = {"core_crest", "core_kurtosis", "core_skew", "core_shape", "core_impulse", "core_band_0_200",
              "core_band_200_500", "core_band_500_1000", "core_entropy"}


def to_core_rate(x, fs):
    """(channels, n) at fs -> (channels, m) at 2 kHz (anti-aliased)."""
    if fs == CORE_FS:
        return x
    g = np.gcd(int(fs), CORE_FS)
    return signal.resample_poly(x, CORE_FS // g, int(fs) // g, axis=-1)


def _core_channel(x):
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    peak = np.max(np.abs(x))
    mean_abs = np.mean(np.abs(x)) + 1e-12
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / CORE_FS)
    tot = p.sum() + 1e-12
    pn = p / tot
    band = lambda a, b: p[(f >= a) & (f < b)].sum() / tot
    return [rms, peak, np.ptp(x), peak / rms, stats.kurtosis(x), stats.skew(x), rms / mean_abs, peak / mean_abs,
            band(1, 200), band(200, 500), band(500, 1000), (f * pn).sum(),
            -(pn[pn > 0] * np.log2(pn[pn > 0])).sum() / np.log2(len(pn)), f[np.argmax(p[1:]) + 1]]


def core_features(vib, fs):
    """vib (channels, n) for ONE 1 s window at fs -> 14 core features (mean over channels)."""
    v = to_core_rate(np.atleast_2d(vib), fs)
    return np.mean([_core_channel(c) for c in v], axis=0)


def process_features(pressure=None, flow=None, temp=None, power=None):
    """Each argument: 1-D array over the window (any rate) or None if the source has no such sensor -> 8 values (NaN if absent)."""
    def ms(x):
        return [np.nan, np.nan] if x is None else [float(np.mean(x)), float(np.std(x))]
    slope = np.nan if temp is None else float(np.polyfit(np.arange(len(temp)), temp, 1)[0]) if len(temp) > 1 else 0.0
    return [*ms(pressure), *ms(flow), np.nan if temp is None else float(np.mean(temp)), slope, *ms(power)] + [np.nan] * 4


def normalise_by_healthy(df, cols, by=("machine", "speed")):
    """Robust z-score of each column against the healthy (label 0) windows of the same operating point (machine and
    speed/load): commissioning records a healthy baseline at each operating point. An operating point without healthy
    windows uses the machine's healthy windows. Scale-free columns are left as they are."""
    out = df.copy()
    for key, idx in df.groupby(list(by)).groups.items():
        part = df.loc[idx]
        ref = part[part.label == 0]
        if ref.empty:
            ref = df[(df.machine == part.machine.iloc[0]) & (df.label == 0)]
        if ref.empty:
            print(f"WARNING: {key} has no healthy windows: not normalised")
            continue
        for c in cols:
            if c in SCALE_FREE or part[c].isna().all():
                continue
            med = ref[c].median()
            iqr = ref[c].quantile(0.75) - ref[c].quantile(0.25)
            out.loc[idx, c] = (part[c] - med) / (iqr if iqr > 0 else (abs(med) + 1e-12))
    return out
