# Real-world data: training and the synthetic-vs-real comparison

The original model (`model.joblib`, `report.json`) was trained only on **simulated** data (`simulate_dataset.py`).
This folder adds real measured data from several public sources and compares, on the **same real test windows**:

| Model | Trained on |
|---|---|
| **S** | simulated data only (the current EdgeSense model) |
| **R** | real data only |
| **S+R** | simulated + real |

## Sources
| Key | Dataset | Signals used | Licence | Cite |
|---|---|---|---|---|
| `nln` | NLN-EMP: motor current and vibration of an e-motor-driven centrifugal pump (Univ. Twente / Royal Netherlands Navy) | 5 accelerometers + 3 currents + 3 voltages, 20 kHz, 118 test conditions | CC0 | Bruinsma et al., *Data in Brief* 52 (2024), doi:10.4121/2b61183e-c14f-4131-829b-cc4822c369d0 |
| `mendeley` | Centrifugal pump multi-fault vibration (Cardiff University) | 1 accelerometer, 2 kHz, 24 classes (bearing, impeller, compound) | CC BY 4.0 | Jiang et al., *Ocean Engineering* 314 (2024) 119697, doi:10.17632/63gjxpn7s6.2 |
| `skab` | Skoltech Anomaly Benchmark, water-pump test rig | 1 Hz: vibration RMS, pressure, flow, temperature, current, voltage | GPL-3.0 | Katser & Kozitsin, SKAB (2020), github.com/waico/SKAB |
| `uci` | Condition monitoring of hydraulic systems (internal pump leakage) | pressure 100 Hz, motor power 100 Hz, flow 10 Hz, temperature and vibration 1 Hz | CC BY 4.0 | Helwig et al., I2MTC 2015, doi:10.24432/C5CW21 |
| `kaist` | Rotating machine under varying load (KAIST) | 4 accelerometers at 25.6 kHz; one motor-current phase and a thermocouple (the other current channels are empty in the files) | CC BY 4.0 | Jung et al., *Data in Brief* 48 (2023) 109049, doi:10.17632/ztmf3m7h5x |
| `mathworks` | Multi-speed centrifugal pump runs, MATLAB Predictive Maintenance Toolbox example (after Isermann, *Fault-Diagnosis Applications*, 2011) | 10 Hz speed, head, discharge, motor torque; healthy + 9 faults × 50 runs | MathWorks example data | mathworks.com/help/predmaint/ug/fault-diagnosis-of-centrifugal-pumps-using-residual-analysis.html |

Raw files go under `data/` (ignored by git). The CIRA industrial pump data (Zenodo 18479728) was checked and left out:
no fault labels, the pumps are idle in part of the files (outlet pressure ~0.45 bar vs ~40 bar running), values update
only every ~30 s, and one file has a broken layout.

KAIST and MathWorks are converted once with extra readers (raw formats are NI TDMS and MATLAB timetables):
```
pip install npTDMS mat-io
python3 -c "import real_sources as r; r.convert_kaist(); r.convert_mathworks()"
```

## Feature sets
* **full**: the 21 features of `features.py` (20 kHz vibration + motor current/voltage). Real sources: `nln`.
* **core**: 14 vibration features computed after resampling to 2 kHz (`common_features.py`), so every vibration source
  has them. Real sources: `nln`, `mendeley`, `kaist`.
* **process**: 8 summaries of pressure, flow, temperature and motor power (`common_features.py`). Real sources: `skab`,
  `uci`, `mathworks` (and temperature/current for `kaist`).

Amplitude features are normalised against each machine's own healthy windows (the commissioning step a real deployment
would do on a new pump). SKAB and UCI only report vibration as a 1 Hz RMS value, stored in `core_rms`.

## Run
```
# 1. NLN-EMP: stream the 20.8 GB archive into features (about 1.5-4 h depending on the 4TU server; ~1 GB of disk)
python3 stream_nln_emp.py stream --outdir data/nln_real
python3 stream_nln_emp.py merge  --outdir data/nln_real --out data/nln_features.csv
# 2. Small sources: download into data/mendeley, data/skab, data/uci_hydraulic, data/kaist (links above)
# 3. One table with all real sources
python3 real_sources.py                      # -> data/real_combined.csv
# 4. Comparison
python3 compare_models.py                    # -> report_comparison.json, comparison.md
# 5. Real-data model for the edge device (NLN-EMP, 96 features)
python3 train_real.py                        # -> model_real.joblib, report_real.json
```
Only the feature tables are kept in `data/` (`nln_features.csv`, `real_combined.csv`, `synthetic_core.csv`, ~85 MB);
steps 4 and 5 run from them. Steps 1-3 need the raw downloads again.

## Results (2026-11-29)
On the **same real NLN-EMP windows**, 21 features of `features.py`:

| Model | ROC AUC | Balanced accuracy | Fault recall | Healthy false alarm |
|---|---|---|---|---|
| S: current `model.joblib` (simulated data only) | 0.57 | 0.50 | 1.00 | 1.00 |
| R: real data, same 21 raw features | — | 0.64 | 0.93 | 0.65 |
| R: real data, 96 features, per-operating-point healthy baseline (`model_real.joblib`) | **0.87** | **0.72** | 0.95 | 0.51 (0.30 at 90 % recall) |

* The simulated model flags every real healthy window (median P(anomaly) 0.93 on healthy windows): it does not transfer.
* The hardest part of the real data is **healthy recordings from different sessions**: NLN-EMP re-assembled the rig
  between measurements, and each healthy session differs from the others about as much as mild faults differ from
  healthy (false alarm by healthy variant: healthy 1 0.95, healthy 2 0.18, healthy 3 0.29, noise 0.55, new motor 0.84).
  The simulator has no session-to-session variation, which is why S fails.
* Weakest faults: stator short (recall 0.36) and angular misalignment (0.75); the rest are at or above 0.94.

Other sources (`comparison.md`, balanced accuracy, real-trained model, test conditions never in training):
UCI 0.98, MathWorks 0.95 (with pump-curve residuals), KAIST 0.90, Mendeley 0.85, SKAB 0.83. The simulated model,
where it can be scored (vibration sources), is 0.50 everywhere. A model trained on the other sources and tested on a
source it never saw drops to 0.48-0.84: a new pump needs its own data, or at least a healthy baseline.

## How the comparison is scored
* Every number is computed on windows the model did not train on: GroupKFold by test condition within a source, plus
  "unseen source" runs where the test source is never in training.
* Headline metric is **balanced accuracy** = (fault recall + 1 − healthy false-alarm rate) / 2, because most sources
  are mostly faults and F1 stays high even when every healthy window is flagged.

## Known limits
* NLN-EMP vibration and electrical signals were recorded separately; windows of the same condition are paired at random.
* Mendeley has a single 30 s healthy recording (split into two halves so held-out healthy windows can be scored).
* UCI also degrades the cooler, valve and accumulator; only pump leakage is the target, the rest is part of the condition.
* `meta_*` columns (rpm, pressure, flow from the NLN-EMP overview sheet) are per-condition constants: never train on them.
* NLN-EMP `Motor-2/100/stator short 2` has no electrical recordings in the archive and is skipped.
* The healthy baseline is computed from all healthy windows of an operating point, including ones later scored, so the
  normalised results are slightly optimistic compared with a baseline recorded once at commissioning.
* KAIST: vibration alone scores 0.51; most of its 0.90 comes from temperature and current, which can drift during a
  test session, so part of it may reflect recording order rather than the faults.
* KAIST is scored by holding out a whole load level (it has one healthy recording per load).
