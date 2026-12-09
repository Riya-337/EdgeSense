"""Load every REAL data source into one table (one row per window) with a shared schema.

Columns: source, machine, condition, group (unit held out together in cross-validation: the condition, or the whole
         operating point where each one has a single healthy recording), label (0 normal / 1 anomalous),
         fault_family, severity, speed (operating point: speed or load),
         the 21 features of features.py (only sources with 20 kHz vibration + motor current/voltage; else NaN),
         CORE_FEATURES and PROCESS_FEATURES of common_features.py (NaN where a source has no such sensor).

Sources (put the raw files under data/, see README_REAL_DATA.md):
  nln       NLN-EMP centrifugal pump, Univ. Twente / Royal Netherlands Navy, CC0      -> stream_nln_emp.py merge output
  mendeley  Cardiff centrifugal pump multi-fault vibration, Jiang et al. 2024, CC BY  -> 24 .xlsx, 2 kHz, 1 accelerometer
  skab      Skoltech Anomaly Benchmark water-pump rig, GPL-3.0                       -> 1 Hz process + vibration RMS
  uci       UCI Condition Monitoring of Hydraulic Systems (pump leakage), CC BY      -> 60 s cycles, 1-100 Hz
  mathworks MATLAB multi-speed centrifugal pump runs (healthy + 9 faults)            -> 10 Hz head/discharge/torque
  kaist     KAIST rotating machine, CC BY                                            -> 25.6 kHz vibration + current/temp
SKAB and UCI only give vibration as a 1 Hz RMS value: it is stored in core_rms; the other core features stay NaN.
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from features import FEATURE_NAMES
from common_features import (CORE_FEATURES, PROCESS_FEATURES, core_features, process_features, fit_pump_curve,
                             pump_curve_residual)

DATA = Path(__file__).parent / "data"
META = ["source", "machine", "condition", "group", "label", "fault_family", "severity", "speed"]
COLUMNS = META + FEATURE_NAMES + CORE_FEATURES + PROCESS_FEATURES


def _frame(rows):
    df = pd.DataFrame(rows)
    if "group" not in df or df["group"].isna().all():
        df["group"] = df["condition"]
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    return df[COLUMNS]


def load_nln(path=DATA / "nln_features.csv"):
    d = pd.read_csv(path, low_memory=False)
    fam = d.fault.str.lower().replace({"new motor": "healthy", "healthy noise": "healthy"})
    fam = fam.where(~fam.str.startswith("healthy"), "healthy")
    out = d[FEATURE_NAMES + CORE_FEATURES].copy()
    out["source"], out["machine"] = "nln", "nln_" + d.setup
    out["condition"], out["label"], out["fault_family"] = "nln/" + d.condition, d.label, fam
    out["severity"], out["speed"] = d.severity.astype(str), d.speed.astype(str)
    return _frame(out.to_dict("records"))


# Mendeley file prefix -> fault family (Chinese names: 正常 normal, 内圈/外圈/滚动体/保持架 inner/outer race/ball/cage,
# 叶轮破裂/磨损/破洞 impeller fracture/wear/hole, 混合 mixed)
MENDELEY_FAMILY = {0: "healthy", **{i: "bearing" for i in (1, 2, 3, 4, 23)}, **{i: "impeller" for i in (5, 6, 7)},
                   **{i: "compound" for i in (*range(11, 23), 24, 25, 26)}}


def load_mendeley(folder=DATA / "mendeley", fs=2000):
    rows = []
    for f in sorted(Path(folder).glob("*.xlsx")):
        k = int(f.name.split("_")[0])
        x = pd.read_excel(f, header=None).iloc[:, 0].to_numpy(float)
        n = len(x) // fs
        for w in range(n):
            # only one healthy recording exists: its two halves are separate groups, so held-out healthy windows can be scored
            cond = f"mendeley/{k}" + ("ab"[2 * w // n] if k == 0 else "")
            rows.append({"source": "mendeley", "machine": "cardiff_pump", "condition": cond,
                         "label": int(k != 0), "fault_family": MENDELEY_FAMILY[k], "severity": "n/a", "speed": "n/a",
                         **dict(zip(CORE_FEATURES, core_features(x[w * fs:(w + 1) * fs], fs)))})
    return _frame(rows)


SKAB_FAMILY = {**{f"other/{i}": "leak" for i in (1, 2, 3, 4)}, **{f"other/{i}": "unbalance" for i in (5, 6, 7, 8, 9)},
               "other/10": "fluid_level", "other/11": "fluid_level", "other/12": "cavitation", "other/13": "cavitation",
               "other/14": "temperature"}


def load_skab(folder=DATA / "skab" / "SKAB-master" / "data", win=10):
    """win-second non-overlapping windows; a window is anomalous if any of its samples is labelled anomalous."""
    rows = []
    for f in sorted(Path(folder).glob("*/*.csv")):
        cond = f"{f.parent.name}/{f.stem}"
        d = pd.read_csv(f, sep=";")
        lab = d["anomaly"].to_numpy() if "anomaly" in d else np.zeros(len(d))
        fam = "valve_closure" if f.parent.name.startswith("valve") else SKAB_FAMILY.get(cond, "healthy")
        for s in range(0, len(d) - win + 1, win):
            w = d.iloc[s:s + win]
            vib = (w.Accelerometer1RMS + w.Accelerometer2RMS) / 2
            p = process_features(w.Pressure.to_numpy(), w["Volume Flow RateRMS"].to_numpy(), w.Temperature.to_numpy(),
                                 (w.Current * w.Voltage).to_numpy())
            a = int(lab[s:s + win].max() > 0)
            rows.append({"source": "skab", "machine": "skab_rig", "condition": f"skab/{cond}", "label": a,
                         "fault_family": fam if a else "healthy", "severity": "n/a", "speed": "n/a",
                         "core_rms": float(vib.mean()), **dict(zip(PROCESS_FEATURES, p))})
    return _frame(rows)


def load_uci(folder=DATA / "uci_hydraulic", win=10):
    """Each 60 s cycle -> 60/win windows. Target = internal pump leakage (0 none, 1 weak, 2 severe).
    Cooler / valve / accumulator degradation also varies in this rig: it is kept in `condition` (a nuisance, like hum)."""
    folder = Path(folder)
    read = lambda n: np.loadtxt(folder / f"{n}.txt")
    ps1, fs1, ts1, eps1, vs1 = read("PS1"), read("FS1"), read("TS1"), read("EPS1"), read("VS1")
    prof = np.loadtxt(folder / "profile.txt", dtype=int)
    rows = []
    for c in range(len(prof)):
        cooler, valve, pump, acc, stable = prof[c]
        cond = f"uci/cooler{cooler}_valve{valve}_pump{pump}_acc{acc}"
        for w in range(60 // win):
            sl = lambda x, hz: x[c, w * win * hz:(w + 1) * win * hz]
            p = process_features(sl(ps1, 100), sl(fs1, 10), sl(ts1, 1), sl(eps1, 100))
            rows.append({"source": "uci", "machine": "uci_hydraulic_rig", "condition": cond, "label": int(pump > 0),
                         "fault_family": "leakage" if pump else "healthy", "severity": str(pump), "speed": "n/a",
                         "core_rms": float(sl(vs1, 1).mean()), **dict(zip(PROCESS_FEATURES, p))})
    return _frame(rows)


MW_MODES = ["Healthy", "ClearanceGapWear", "ImpellerOutletDeposit", "ImpellerInletDeposit", "AbrasiveWear",
            "BrokenBlade", "Cavitation", "SpeedSensorBias", "FlowmeterBias", "PressureSensorBias"]
MW_FAMILY = {"Healthy": "healthy", "ClearanceGapWear": "wear", "AbrasiveWear": "wear", "ImpellerOutletDeposit": "impeller",
             "ImpellerInletDeposit": "impeller", "BrokenBlade": "impeller", "Cavitation": "cavitation",
             "SpeedSensorBias": "sensor_fault", "FlowmeterBias": "sensor_fault", "PressureSensorBias": "sensor_fault"}


def convert_mathworks(mat=DATA / "mathworks" / "MultiSpeedOperationData.mat", out=DATA / "mathworks" / "runs.csv.gz"):
    """One-off: the .mat stores MATLAB timetables, which need the `mat-io` package (pip install mat-io) to read."""
    from matio import load_from_mat
    m = load_from_mat(str(mat))
    parts = []
    for i, mode in enumerate(MW_MODES):
        for r, cell in enumerate(m["HealthyEnsemble" if i == 0 else f"Fault{i}Ensemble"]):
            d = cell[0].reset_index(drop=True)
            d.insert(0, "mode", mode); d["run"] = r
            parts.append(d)
    pd.concat(parts).to_csv(out, index=False)


def load_mathworks(path=DATA / "mathworks" / "runs.csv.gz", win=10, hz=10):
    """MathWorks multi-speed centrifugal pump runs (Predictive Maintenance Toolbox example, after Isermann 2011):
    10 Hz speed (rpm), head, discharge, pump/motor torque; 10 modes x 50 runs of 55 s. `win`-second windows."""
    d = pd.read_csv(path)
    h = d[d["mode"] == "Healthy"]   # commissioning: the healthy pump curve of this machine
    c_head = fit_pump_curve(h.Speed, h.Discharge, h.Head)
    c_torque = fit_pump_curve(h.Speed, h.Discharge, h.PumpTorque)
    rows = []
    for (mode, run), g in d.groupby(["mode", "run"], sort=False):
        for s in range(0, len(g) - win * hz + 1, win * hz):
            w = g.iloc[s:s + win * hz]
            power = (w.MotorTorque * w.Speed * 2 * np.pi / 60).to_numpy()
            p = process_features(w.Head.to_numpy(), w.Discharge.to_numpy(), None, power)
            rh = pump_curve_residual(c_head, w.Speed, w.Discharge, w.Head)
            rt = pump_curve_residual(c_torque, w.Speed, w.Discharge, w.PumpTorque)
            p[-4:] = [rh.mean(), rh.std(), rt.mean(), rt.std()]
            rows.append({"source": "mathworks", "machine": "mathworks_pump", "condition": f"mathworks/{mode}/run{run}",
                         "label": int(mode != "Healthy"), "fault_family": MW_FAMILY[mode], "severity": "n/a",
                         "speed": "n/a", **dict(zip(PROCESS_FEATURES, p))})   # speed varies within a run: in the residuals
    return _frame(rows)


def _tdms_channels(path):
    """{'vib'|'cur'|'temp': (list of 1-D arrays, fs)} from one KAIST TDMS file (needs `pip install npTDMS`)."""
    from nptdms import TdmsFile
    out = {}
    for g in TdmsFile.read(path).groups():
        for c in g.channels():
            if len(c) == 0:
                continue
            unit = c.properties.get("unit_string", "")
            kind = "cur" if unit == "A" else "temp" if "C" in unit else "vib"
            fs = round(1 / c.properties["wf_increment"])
            out.setdefault(kind, ([], fs))[0].append(c[:])
    return out


def _kaist_vibration(path):
    """Vibration .mat (Siemens Test.Lab export): Signal.y_values.values is (n, 4) in g, Signal.x_values.increment in s."""
    from scipy.io import loadmat
    s = loadmat(path, squeeze_me=True, struct_as_record=False)["Signal"]
    return s.y_values.values.T.astype(float), round(1 / s.x_values.increment)


def convert_kaist(folder=DATA / "kaist", out=DATA / "kaist" / "features.csv"):
    """One-off: KAIST vibration .mat + current/temperature .tdms -> per-window features.
    Each zip member is extracted alone, processed and deleted."""
    import zipfile, tempfile
    folder = Path(folder)
    vz, cz = zipfile.ZipFile(folder / "vibration.zip"), zipfile.ZipFile(folder / "current_temp.zip")
    cur_by_stem = {Path(n).stem: n for n in cz.namelist() if n.endswith(".tdms")}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in sorted(n for n in vz.namelist() if n.endswith(".mat")):
            stem = Path(name).stem
            vib, fs = _kaist_vibration(vz.extract(name, tmp))
            other = _tdms_channels(cz.extract(cur_by_stem[stem], tmp)) if stem in cur_by_stem else {}
            for f in Path(tmp).rglob("*.*"):
                f.unlink()
            load, fault = stem.split("_")[0], stem.split("_")[1].lower()
            sev = stem.split("_")[2] if stem.count("_") > 1 else "0"
            fam = next(v for k, v in (("normal", "healthy"), ("bpf", "bearing"), ("misal", "misalignment"),
                                      ("unbal", "unbalance")) if fault.startswith(k))   # one file is named 'Unbalalnce'
            for w in range(vib.shape[1] // fs):
                sl = lambda arr, rate: arr[w * rate:(w + 1) * rate] if len(arr) >= (w + 1) * rate else None
                temp = sl(other["temp"][0][0], other["temp"][1]) if "temp" in other else None
                cur = sl(other["cur"][0][0], other["cur"][1]) if "cur" in other else None
                p = process_features(None, None, temp, None if cur is None else np.sqrt(np.mean(cur ** 2)) * np.ones(1))
                rows.append({"source": "kaist", "machine": "kaist_rig", "condition": f"kaist/{stem}",
                             "label": int(fault != "normal"), "fault_family": fam, "severity": sev, "speed": load,
                             **dict(zip(CORE_FEATURES, core_features(vib[:, w * fs:(w + 1) * fs], fs))),
                             **dict(zip(PROCESS_FEATURES, p))})
            print(f"{stem}: {vib.shape[0]} accelerometers at {fs} Hz, {vib.shape[1] // fs} windows", flush=True)
    _frame(rows).to_csv(out, index=False)


def load_kaist(path=DATA / "kaist" / "features.csv"):
    """KAIST rotating machine (motor + rotor rig, 3010 rpm, 0/2/4 Nm load): 4 accelerometers at 25.6 kHz, one motor-current
    phase and a thermocouple. Only one current phase is recorded, so the 21 features of features.py cannot be computed;
    KAIST contributes core vibration features, temperature and current RMS (stored in proc_power_mean)."""
    d = pd.read_csv(path, dtype={"severity": str, "speed": str})
    d["group"] = "kaist/" + d.speed   # one healthy recording per load: hold out a whole load, never just its healthy run
    return _frame(d.to_dict("records"))


LOADERS = {"nln": load_nln, "mendeley": load_mendeley, "skab": load_skab, "uci": load_uci, "mathworks": load_mathworks,
           "kaist": load_kaist}


def main(sources, out):
    parts = []
    for s in sources:
        try:
            d = LOADERS[s]()
        except FileNotFoundError as e:
            print(f"SKIP {s}: {e}"); continue
        print(f"{s:9s} {len(d):6d} windows | {d.condition.nunique():4d} conditions | anomalous {d.label.mean():.2f} | "
              f"families {sorted(d.fault_family.unique())}")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} windows from {df.source.nunique()} sources -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    ap.add_argument("--out", default=str(DATA / "real_combined.csv"))
    a = ap.parse_args()
    main(a.sources, a.out)
