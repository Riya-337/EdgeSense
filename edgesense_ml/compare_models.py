"""Synthetic-trained vs real-trained models, scored on the SAME real windows -> report_comparison.json + comparison.md.

Models (all the Random Forest of train.py: 200 trees, balanced classes, seed 0, so only the training data differs):
  S    trained on simulated data only (simulate_dataset.py) - the current EdgeSense model
  R    trained on real data only
  S+R  trained on simulated + real data
Experiments:
  full   21 features of features.py, test source NLN-EMP (the only real source with 20 kHz vibration + motor current/voltage).
         S = model.joblib as shipped; R and S+R: GroupKFold(5) by group (= condition) on NLN-EMP.
  core   14 vibration features at 2 kHz (common_features.py), test sources = every source with vibration waveforms
         (NLN-EMP, Mendeley, KAIST).
         S = trained on core features of freshly simulated windows; R and S+R: GroupKFold(5) by group within each
         source (other real sources always in training) and leave-one-source-out (test source never seen).
  all    core + process features, all real sources (no simulated process data exists, so S is n/a).
Every score is computed on windows the model did not train on. Features except the scale-free ones are normalised
against each machine's own healthy windows (common_features.normalise_by_healthy), simulated data against its own.
"""
import argparse, json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from features import FEATURE_NAMES, FS
from common_features import CORE_FEATURES, PROCESS_FEATURES, core_features, normalise_by_healthy
from train import rf, scores
import simulate_dataset as sim

HERE = Path(__file__).parent


def synthetic_core(path, per_fault=20, per_healthy=90, seed=0):
    """Core features of simulated windows (same simulator, same faults/severities/speeds/hum as simulated_features.csv)."""
    if Path(path).exists():
        return pd.read_csv(path)
    sim.window_features = lambda vib, cur, volt: core_features(vib, FS)   # keep the simulator, swap the feature extractor
    tasks, sd = [], seed + 7_000_000                                         # seeds disjoint from simulated_features.csv
    for fault, (n, _) in sim.FAULTS.items():
        for si in range(n):
            for spd in sim.SPEEDS:
                tasks.append((fault, (si, n), spd, 0, per_fault, sd, 0.25)); sd += 100000
    for h in sim.HEALTHY:
        for spd in sim.SPEEDS:
            tasks.append((h, (0, 1), spd, 0, per_healthy, sd, 0.25)); sd += 100000
    rows = [r for t in tasks for r in sim.run_chunk(t)]
    df = pd.DataFrame(rows, columns=CORE_FEATURES + ["label", "fault", "severity", "speed", "condition", "hum"])
    df["machine"], df["source"] = "synthetic", "synthetic"
    df.to_csv(path, index=False)
    return df


def metrics(y, p):
    s = scores(y, p)
    fa = float(p[y == 0].mean()) if (y == 0).any() else None
    # balanced accuracy = mean of fault recall and healthy specificity: F1 alone hides false alarms when faults dominate
    bal = None if fa is None or not (y == 1).any() else round((s["recall"] + 1 - fa) / 2, 4)
    return {**{k: round(v, 4) for k, v in s.items()}, "balanced_accuracy": bal,
            "healthy_false_alarm": None if fa is None else round(fa, 4),
            "n_windows": int(len(y)), "n_healthy": int((y == 0).sum())}


def oof(train_extra, test, cols, n_splits=5):
    """Out-of-fold predictions on `test`, grouped by `group` (see real_sources.py); `train_extra` is added to every
    training fold."""
    pred = np.zeros(len(test), int)
    g = test.group.to_numpy()
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(g)))).split(test, groups=g):
        train = pd.concat([train_extra, test.iloc[tr]]) if len(train_extra) else test.iloc[tr]
        pred[te] = rf().fit(train[cols], train.label).predict(test.iloc[te][cols])
    return pred


def exp_full(real, synth_full, model_path):
    nln = real[real.source == "nln"].reset_index(drop=True)
    if nln.empty:
        return {"skipped": "no NLN-EMP windows yet (run stream_nln_emp.py stream + merge, then real_sources.py)"}
    y = nln.label.to_numpy()
    s_model = joblib.load(model_path)["model"]
    out = {"test_source": "nln", "features": len(FEATURE_NAMES),
           "S": metrics(y, s_model.predict(nln[FEATURE_NAMES])),
           "R": metrics(y, oof(nln.iloc[:0], nln, FEATURE_NAMES)),
           "S+R": metrics(y, oof(synth_full, nln, FEATURE_NAMES))}
    return {"nln": out}


def exp_core(real, synth):
    vib = real[real[CORE_FEATURES[1:]].notna().all(axis=1)]           # sources with full vibration waveforms
    s_model = rf().fit(synth[CORE_FEATURES], synth.label)
    res = {}
    for src in sorted(vib.source.unique()):
        test = vib[vib.source == src].reset_index(drop=True)
        others = vib[vib.source != src]
        y = test.label.to_numpy()
        r = {"S": metrics(y, s_model.predict(test[CORE_FEATURES])),
             "R": metrics(y, oof(others, test, CORE_FEATURES)),
             "S+R": metrics(y, oof(pd.concat([synth, others]), test, CORE_FEATURES))}
        if len(others):
            r["R_unseen_source"] = metrics(y, rf().fit(others[CORE_FEATURES], others.label).predict(test[CORE_FEATURES]))
            both = pd.concat([synth, others])
            r["S+R_unseen_source"] = metrics(y, rf().fit(both[CORE_FEATURES], both.label).predict(test[CORE_FEATURES]))
        res[src] = r
    return res


def exp_all(real):
    cols = CORE_FEATURES + PROCESS_FEATURES
    res = {}
    for src in sorted(real.source.unique()):
        test = real[real.source == src].reset_index(drop=True)
        others = real[real.source != src]
        y = test.label.to_numpy()
        res[src] = {"S": None, "R": metrics(y, oof(others, test, cols)),
                    "R_unseen_source": metrics(y, rf().fit(others[cols], others.label).predict(test[cols]))}
    return res


def markdown(rep):
    num = lambda v: "–" if v is None else f"{v:.2f}"
    f = lambda m: "n/a" if not m else (f"bal.acc {num(m['balanced_accuracy'])} · F1 {m['f1']:.2f} · recall {m['recall']:.2f}"
                                       f" · false alarm {num(m['healthy_false_alarm'])}")
    lines = ["# Synthetic vs real training — same real test windows", "",
             "Generated by `compare_models.py`; every number is on windows the model did not train on.", ""]
    for name, title in (("full", "Full 21 features (20 kHz vibration + motor current)"),
                        ("core", "Core vibration features (14, 0–1 kHz)"), ("all", "All real sources (core + process)")):
        exp = rep[name]
        lines += [f"## {title}", ""]
        if "skipped" in exp:
            lines += [f"_{exp['skipped']}_", ""]; continue
        keys = [k for k in ("S", "R", "S+R", "R_unseen_source", "S+R_unseen_source") if any(k in v for v in exp.values())]
        lines += ["| Test source | windows | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
        for src, v in exp.items():
            n = next(m["n_windows"] for m in v.values() if isinstance(m, dict) and "n_windows" in m)
            lines.append(f"| {src} | {n} | " + " | ".join(f(v.get(k)) for k in keys) + " |")
        lines.append("")
    lines += ["S = simulated data only · R = real data only · S+R = both · *_unseen_source = test source never in training.",
              "False alarm = share of healthy windows flagged as anomalous. Balanced accuracy = (fault recall + 1 − false alarm) / 2:"
              " the headline number, because F1 looks high whenever most windows are faults."]
    return "\n".join(lines) + "\n"


def main(real_csv, synth_full_csv, synth_core_csv, model_path, report, md):
    real = pd.read_csv(real_csv, dtype={"severity": str, "speed": str})
    real_n = normalise_by_healthy(real, CORE_FEATURES + PROCESS_FEATURES)
    synth = normalise_by_healthy(synthetic_core(synth_core_csv), CORE_FEATURES)
    synth_full = pd.read_csv(synth_full_csv)
    print("sources:", real.groupby("source").size().to_dict())
    rep = {"full": exp_full(real, synth_full, model_path), "core": exp_core(real_n, synth), "all": exp_all(real_n),
           "sources": {s: {"windows": int(len(d)), "conditions": int(d.condition.nunique()),
                           "anomalous_share": round(float(d.label.mean()), 4)} for s, d in real.groupby("source")}}
    json.dump(rep, open(report, "w"), indent=2)
    Path(md).write_text(markdown(rep))
    print(Path(md).read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default=str(HERE / "data" / "real_combined.csv"))
    ap.add_argument("--synthetic", default=str(HERE / "simulated_features.csv"))
    ap.add_argument("--synthetic-core", default=str(HERE / "data" / "synthetic_core.csv"))
    ap.add_argument("--model", default=str(HERE / "model.joblib"))
    ap.add_argument("--report", default=str(HERE / "report_comparison.json"))
    ap.add_argument("--md", default=str(HERE / "comparison.md"))
    a = ap.parse_args()
    main(a.real, a.synthetic, a.synthetic_core, a.model, a.report, a.md)
