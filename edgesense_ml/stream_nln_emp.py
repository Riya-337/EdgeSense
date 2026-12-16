"""Build features from the REAL NLN-EMP dataset by streaming the 4TU archive (no 20.8 GB download + 90 GB extraction on disk).

Real layout (read from the archive itself, not the paper): the 20.8 GB .7z holds Dataset/Dataset.7z (stored), which holds
  {Electric|Vibration}/{Motor-2|Motor-4}/{50|75|100|70}/<condition>/<Modality>_<Motor>_<speed>_time-<condition>-chN.csv
ONE file per channel; columns `time,0,...,9` = 10 repeated recordings of that channel (vibration 12 s, electrical 15 s, 20 kHz).
build_dataset.py assumes channels-as-columns, so it would treat the 10 repetitions as 10 channels and drop every window.

The archive layout is in nln_emp_index.json (made from the archive headers; the archive has a fixed MD5, see 4TU page).
Electrical blocks come first in the stream, so each condition's supply frequency f0 is known before its vibration arrives.
Motor-2 is a 4-pole motor (1480 rpm at 50 Hz), Motor-4 a 2-pole one (2070 rpm at 35 Hz): shaft speed uses the right pole count
(features.py's SLIP_RATIO=0.98 assumes 2 poles, i.e. 2x too high for Motor-2).

Step 1 (hours: 4TU serves ~0.5 MB/s per connection, so --workers parallel range requests are used):
    python3 stream_nln_emp.py stream --outdir nln_real
Step 2 (seconds): pair vibration and electrical windows of the same condition -> train.py-compatible CSV
    python3 stream_nln_emp.py merge --outdir nln_real --out nln_features.csv && python3 train.py --csv nln_features.csv
Re-running `stream` skips conditions already written but still has to download everything again (the stream is sequential).
"""
import argparse, io, json, lzma, re, time, urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from features import FEATURE_NAMES, VIB_FEATURES, ELEC_FEATURES, EXTRA_FEATURES, FS, split_windows, _electrical, _vib_channel
from common_features import CORE_FEATURES, core_features

HERE = Path(__file__).parent
PIECE = 8 << 20
SHAFT_PER_F0 = {"Motor-2": 0.987 / 2, "Motor-4": 0.986}   # (1 - slip) / pole pairs, from the measurement overview rpm
VIB15 = VIB_FEATURES + EXTRA_FEATURES[1:]                  # per-channel vibration features (shaft_hz is per window, not per channel)
EXPECTED_CH = {"Electric": 6, "Vibration": 5}


def _fetch(url, a, b):
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == b - a:
                return data
        except Exception as e:  # network hiccup: back off and retry the same range
            print(f"  retry {a}-{b}: {e}")
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"range {a}-{b} failed 12 times")


def http_bytes(url, start, end, workers):
    """Yield bytes [start, end) in order, fetched as parallel range requests with bounded look-ahead."""
    pieces = iter((s, min(s + PIECE, end)) for s in range(start, end, PIECE))
    with ThreadPoolExecutor(workers) as ex:
        futs = deque(ex.submit(_fetch, url, *p) for _, p in zip(range(2 * workers), pieces))
        while futs:
            data = futs.popleft().result()
            nxt = next(pieces, None)
            if nxt:
                futs.append(ex.submit(_fetch, url, *nxt))
            yield data


def lzma2(props_hex):
    pb = bytes.fromhex(props_hex)[0]
    ds = 0xFFFFFFFF if pb == 40 else (2 | (pb & 1)) << (pb // 2 + 11)
    return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": ds}])


def inner_files(idx, workers):
    """Yield (path, bytes) for every file of the inner archive, decoding outer and inner LZMA2 on the fly."""
    outer = lzma2(idx["outer_props"])
    start = idx["outer_pack_start"]
    skip, blocks = idx["inner_pack_start"], deque(idx["blocks"])
    blk, left, dec, files, cur, done_mb = None, 0, None, None, bytearray(), 0
    for raw in http_bytes(idx["url"], start, start + idx["outer_pack_size"], workers):
        done_mb += len(raw) / 1e6
        data = outer.decompress(raw)
        if skip:
            data, skip = data[skip:], max(0, skip - len(data))
        while data:
            if blk is None:
                if not blocks:
                    return
                blk = blocks.popleft(); left = blk["packsize"]; dec = lzma2(blk["props"]); files = deque(blk["files"])
            take, data = data[:left], data[left:]
            left -= len(take)
            cur += dec.decompress(take)
            while files and len(cur) >= files[0][1]:
                name, size = files.popleft()
                yield name, bytes(cur[:size]), done_mb
                del cur[:size]
            if left == 0:
                blk = None


def cond_info(cond):
    """'healthy 2' -> ('healthy', '2', 0); 'coupling 2D' -> ('coupling', '2D', 1); 'new motor' is a healthy baseline motor."""
    m = re.match(r"^(.*?)\s+(\d+\w?)$", cond)
    fam, sev = (m.group(1), m.group(2)) if m else (cond, "0")
    healthy = cond.lower().startswith("healthy") or cond.lower() == "new motor"
    return fam, sev, 0 if healthy else 1


def process(mod, setup, speed, cond, chans, f0s):
    """chans: {ch: (n, reps) array}. Returns feature rows for every 1 s window of every repetition."""
    order = sorted(chans)
    reps = min(chans[c].shape[1] for c in order)
    rows = []
    for r in range(reps):
        sig = np.stack([chans[c][:, r] for c in order])
        sig = sig[:, ~np.isnan(sig).any(axis=0)]
        for w, win in enumerate(split_windows(sig)):
            if mod == "Electric":
                el, f0 = _electrical(win[:3], win[3:6])
                rows.append([setup, speed, cond, r, w, f0, *el])
            else:
                f0 = f0s.get((setup, speed, cond), 50.0 * int(speed) / 100)  # nominal VFD frequency if electrical is missing
                fr = SHAFT_PER_F0[setup] * f0
                per = np.array([_vib_channel(c, fr, True) for c in win])     # (5, 15)
                rows.append([setup, speed, cond, r, w, fr, *per.mean(axis=0), *per.ravel(), *core_features(win, FS)])
    return rows


def stream(outdir, workers, max_conditions):
    idx = json.loads((HERE / "nln_emp_index.json").read_text())
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    head = {"Electric": ["setup", "speed", "cond", "rep", "win", "f0"] + ELEC_FEATURES,
            "Vibration": ["setup", "speed", "cond", "rep", "win", "shaft_hz"] + VIB15
                         + [f"ch{k}_{n}" for k in range(1, 6) for n in VIB15] + CORE_FEATURES}
    paths = {m: outdir / f"{m.lower()}_windows.csv" for m in head}
    done, f0s = set(), {}
    for m, p in paths.items():
        if p.exists():
            d = pd.read_csv(p, dtype={"speed": str})
            done |= {(m, *k) for k in d[["setup", "speed", "cond"]].drop_duplicates().itertuples(index=False)}
            if m == "Electric":
                f0s.update(d.groupby(["setup", "speed", "cond"]).f0.median().to_dict())
        else:
            pd.DataFrame(columns=head[m]).to_csv(p, index=False)
    pending, n_done, t0 = {}, 0, time.time()
    for name, data, mb in inner_files(idx, workers):
        mod, setup, speed, cond = name.split("/")[:4]
        key = (mod, setup, speed, cond)
        if key in done:
            continue
        ch = int(re.search(r"-ch(\d+)\.csv$", name).group(1))
        pending.setdefault(key, {})[ch] = pd.read_csv(io.BytesIO(data)).iloc[:, 1:].to_numpy(float)
        if len(pending[key]) < EXPECTED_CH[mod]:
            continue
        rows = process(mod, setup, speed, cond, pending.pop(key), f0s)
        pd.DataFrame(rows, columns=head[mod]).to_csv(paths[mod], mode="a", header=False, index=False)
        if mod == "Electric":
            f0s[(setup, speed, cond)] = float(np.median([r[5] for r in rows]))
        done.add(key); n_done += 1
        print(f"{'/'.join(key)}: {len(rows)} windows | {mb / 1e3:.1f} of 20.8 GB streamed, {mb / (time.time() - t0):.2f} MB/s", flush=True)
        if max_conditions and n_done >= max_conditions:
            break
    for key, ch in pending.items():
        print(f"WARNING: {'/'.join(key)} incomplete (channels {sorted(ch)}), skipped")


def merge(outdir, out, seed=0):
    outdir, rng = Path(outdir), np.random.default_rng(seed)
    vib = pd.read_csv(outdir / "vibration_windows.csv", dtype={"speed": str})
    ele = pd.read_csv(outdir / "electric_windows.csv", dtype={"speed": str})
    ov = pd.read_csv(HERE / "nln_emp_measurement_overview.csv")
    ov = ov[pd.to_numeric(ov.speed_pct, errors="coerce").notna()]   # 'Healthy noise' row with two setups at once is skipped
    meta = {}
    for r in ov.itertuples():
        sev = "" if pd.isna(r.severity) else f" {r.severity}"
        meta[(r.setup.replace("motor ", "Motor-"), str(round(float(r.speed_pct) * 100)), f"{r.failure}{sev}".lower())] = \
            (r.rpm, r.pressure_bar, r.flow_m3h)
    rows = []
    for (setup, speed, cond), v in vib.groupby(["setup", "speed", "cond"]):
        e = ele[(ele.setup == setup) & (ele.speed == speed) & (ele.cond == cond)]
        if e.empty:
            print(f"WARNING: {setup}/{speed}/{cond} has no electrical windows, skipped"); continue
        # vibration and electrical were recorded separately (not synchronised): pair windows at random within the condition
        e = e.iloc[rng.choice(len(e), len(v), replace=len(e) < len(v))].reset_index(drop=True)
        fam, sev, label = cond_info(cond)
        rpm, p, q = meta.get((setup, speed, cond.lower()), (np.nan,) * 3)
        d = v.reset_index(drop=True).drop(columns=["rep", "win"])
        d[ELEC_FEATURES] = e[ELEC_FEATURES].to_numpy()
        d["label"], d["fault"], d["severity"] = label, fam, sev
        d["condition"] = f"{setup}/{speed}/{cond}"
        d["meta_rpm"], d["meta_pressure_bar"], d["meta_flow_m3h"] = rpm, p, q
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    per_ch = [c for c in df if c.startswith("ch")]
    df = df[FEATURE_NAMES + per_ch + CORE_FEATURES + ["label", "fault", "severity", "speed", "setup", "condition",
                                      "meta_rpm", "meta_pressure_bar", "meta_flow_m3h"]]
    df.to_csv(out, index=False)
    print(df.groupby("condition").label.first().to_string())
    print(f"{len(df)} windows, {df.condition.nunique()} conditions, {len(FEATURE_NAMES) + len(per_ch)} + {len(CORE_FEATURES)} core features, "
          f"anomalous share {df.label.mean():.2f} -> {out}")
    print("meta_* are per-condition constants from the overview sheet: do NOT train on them (they identify the condition).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stream", "merge"])
    ap.add_argument("--outdir", default="nln_real")
    ap.add_argument("--out", default="nln_features.csv")
    ap.add_argument("--workers", type=int, default=6, help="parallel HTTP range requests (12 triggers HTTP 429 from 4TU)")
    ap.add_argument("--max-conditions", type=int, default=0, help="stop after N conditions (for a quick test)")
    a = ap.parse_args()
    stream(a.outdir, a.workers, a.max_conditions) if a.step == "stream" else merge(a.outdir, a.out)
