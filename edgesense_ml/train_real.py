"""Train the REAL-data EdgeSense model on NLN-EMP (the only real source with the edge device's sensors: 5 accelerometers +
3-phase current/voltage at 20 kHz) -> model_real.joblib + report_real.json.

Features: the 21 of features.py + 75 per-accelerometer features (stream_nln_emp.py), normalised against the healthy
windows of the same operating point (setup + speed): on a new pump this baseline is recorded at commissioning.
Evaluation: GroupKFold(5) by condition (every scored window comes from a recording the model never saw). Reported:
balanced accuracy, ROC AUC (threshold-free), healthy false-alarm rate per healthy variant, recall per fault family,
and the false-alarm rate at the probability threshold that keeps 90 % fault recall.
"""
import argparse, json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from features import FEATURE_NAMES
from common_features import SCALE_FREE
from train import rf, scores

HERE = Path(__file__).parent


def baseline(df, cols):
    """{(setup, speed): {col: (median, iqr)}} from the healthy windows of each operating point."""
    out = {}
    for key, g in df[df.label == 0].groupby(["setup", "speed"]):
        q1, q2, q3 = (g[cols].quantile(q) for q in (0.25, 0.5, 0.75))
        out[tuple(map(str, key))] = {c: (float(q2[c]), float(q3[c] - q1[c])) for c in cols if c not in SCALE_FREE}
    return out


def apply_baseline(df, cols, base):
    out = df.copy()
    for key, idx in df.groupby(["setup", "speed"]).groups.items():
        for c, (med, iqr) in base[tuple(map(str, key))].items():
            out.loc[idx, c] = (df.loc[idx, c] - med) / (iqr if iqr > 0 else abs(med) + 1e-12)
    return out


def main(csv, model_out, report_out):
    d = pd.read_csv(csv, low_memory=False)
    d["speed"] = d.speed.astype(str)
    cols = FEATURE_NAMES + [c for c in d if c.startswith("ch")]
    X = apply_baseline(d, cols, baseline(d, cols))
    y, g = d.label.to_numpy(), d.condition.to_numpy()
    prob = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g):
        prob[te] = rf().fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[te][cols])[:, 1]
    pred = (prob >= 0.5).astype(int)
    h = y == 0
    thr90 = float(np.quantile(prob[~h], 0.10))            # threshold keeping 90 % of fault windows flagged
    s = scores(y, pred)
    rep = {
        "data": "NLN-EMP (real), GroupKFold(5) by condition", "n_windows": int(len(d)), "n_conditions": int(d.condition.nunique()),
        "n_features": len(cols), "features": cols,
        "threshold_0.5": {**{k: round(v, 4) for k, v in s.items()}, "healthy_false_alarm": round(float(pred[h].mean()), 4),
                          "balanced_accuracy": round((s["recall"] + 1 - pred[h].mean()) / 2, 4)},
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "at_90pct_recall": {"threshold": round(thr90, 4), "healthy_false_alarm": round(float((prob[h] >= thr90).mean()), 4)},
        "false_alarm_by_healthy_variant": {k: round(float(v), 4) for k, v in
                                           pd.Series(pred[h]).groupby(d.condition[h].str.split("/").str[-1].values).mean().items()},
        "recall_by_fault": {k: round(float(v), 4) for k, v in pd.Series(pred[~h]).groupby(d.fault[~h].values).mean().items()},
    }
    final = rf().fit(X[cols], y)
    joblib.dump({"model": final, "features": cols, "baseline": baseline(d, cols), "scale_free": sorted(SCALE_FREE),
                 "note": "normalise features with `baseline` of the pump's operating point before predict (train_real.apply_baseline)"},
                model_out)
    json.dump(rep, open(report_out, "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("threshold_0.5", "roc_auc", "at_90pct_recall", "false_alarm_by_healthy_variant")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(HERE / "data" / "nln_features.csv"))
    ap.add_argument("--model", default=str(HERE / "model_real.joblib"))
    ap.add_argument("--report", default=str(HERE / "report_real.json"))
    a = ap.parse_args()
    main(a.csv, a.model, a.report)
