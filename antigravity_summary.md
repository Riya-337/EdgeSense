# EdgeSense: The Complete, Plain-English Guide

Imagine you own a factory with big industrial water pumps. When a pump starts to break—maybe a bearing is wearing out, a shaft is slightly bent, or air bubbles are damaging the impeller—it doesn't just silently die. It **shakes differently** and **draws electricity differently**, just like a car engine sounds different before it breaks down.

**EdgeSense** is a smart monitoring system that listens to those vibrations and electrical signals every second, figures out if a pump is healthy or broken, and decides **where** to do the thinking:
- **On the Cloud (Azure)** when the internet is fast and everything is normal.
- **On the Local Edge (a small computer right next to the pump)** when the internet is slow/broken, or when the pump is shaking so violently that it's an **emergency** and we can't wait for the internet.

This guide explains **every single piece** of EdgeSense—every dataset, every math formula, every AI model, every test result, every cloud/edge threshold, and every single tab and graph on the dashboard—in plain English.

---

## 1. The Big Picture: How EdgeSense Works

1. **Sensors** on the pump record vibrations (shaking) and electrical currents/voltages.
2. **Feature Extraction** turns raw, wiggly sensor waves into neat summary numbers (like "how loud is the shaking?" or "is the electricity uneven?").
3. **The AI Brain (Random Forest)** looks at those summary numbers and outputs a **Confidence Score** between `0.0` and `1.0` (0% to 100% chance that something is wrong). If it's `0.50` (50%) or higher, it flags an **Anomaly**.
4. **The Decision Engine** checks how bad the shaking is and how fast the internet is, then routes the data to either **Azure Cloud** or **Local Edge**.
5. **The Web Dashboard** shows everything live: graphs, alerts, model scores, and system limits.

---

## 2. The Datasets (Where the Data Comes From)

EdgeSense uses two kinds of data: **Simulated (fake, computer-generated)** data and **Real** data from actual physical pumps.

### A. The Simulated Dataset (`simulate_dataset.py`)
Because real broken pumps are expensive to break on purpose, the project first built a realistic pump simulator.
- **How fast it records:** `20,000` times per second (`20 kHz`).
- **Window size:** `1 second` at a time (`20,000` data points per window, non-overlapping).
- **Sensors per window:**
  - `5` vibration sensors (channels `0–2` on the motor side, `3–4` on the pump side)
  - `3` motor current sensors (3-phase electricity)
  - `3` voltage sensors (3-phase electricity)
- **Speeds tested:** `50%`, `75%`, and `100%` of rated speed (`49.0 Hz` shaft speed at 100%, with `5` pump vanes).
- **Total size:** **22,500 windows** across **183 different conditions** (`76.0%` are faults, `24.0%` are healthy).
  - **4 Healthy variants** (450 windows × 3 speeds × 4 variants = **5,400 healthy windows**):
    - `Healthy 1`, `Healthy 2`, `Healthy 3`
    - `Healthy noisy environment` (adds extra background noise: `0.03` broadband noise + `100 Hz` tone at `0.03` + `150 Hz` tone at `0.02`).
  - **18 Fault families** (100 windows × 57 fault-severity combos × 3 speeds = **17,100 fault windows**):
    - *Bearings:* `Bearing motor BPFO` (3 severities), `Bearing motor BPFI` (3 severities), `Bearing pump BPFI+BPFO` (3 severities), `Bearing motor BSF` (1 severity), `Bearing grease contamination` (1 severity).
    - *Misalignment:* `Misalignment angular` (5 severities), `Misalignment parallel` (4 severities), `Misalignment combination` (4 severities).
    - *Unbalance:* `Unbalance motor` (6 severities), `Unbalance pump` (3 severities).
    - *Mechanical / Hydraulic:* `Loose foot` (2 severities), `Soft foot` (2 severities), `Coupling degradation` (4 severities), `Cavitation` (9 severities), `Impeller damage` (3 severities), `Bent shaft` (1 severity).
    - *Electrical:* `Stator winding short` (2 severities), `Broken rotor bar` (1 severity).

#### What is "Hum Augmentation" (`draw_hum`)?
In real factories, electrical wires and nearby machines create a steady background electrical "hum" (like the buzz you hear near a power transformer). Without training on this hum, an AI might hear the hum on a **healthy** pump and panic, thinking it's broken!
- So, during simulation, with a **25% chance (`--hum-prob 0.25`)** on any window (healthy or faulty), the simulator adds:
  - `1 to 3` random mains-harmonic tones picked from `[50, 100, 150, 200] Hz`, each with a random loudness between `0.01` and `0.05`.
  - Plus random broadband static noise between `0` and `0.03`.

---

### B. The 6 Real-World Datasets (`real_sources.py`)
The project also combines **6 real-world datasets** into `data/real_combined.csv` (**53,153 windows total**):

1. **NLN-EMP (`nln`, `stream_nln_emp.py`)** — *The main real dataset* (University of Twente / Royal Netherlands Navy centrifugal pump):
   - **27,552 windows** (`9,936` healthy, `17,616` fault = `63.94%` anomalous) across **114 conditions**.
   - `20 kHz`, `1 s` windows; 5 accelerometers + 3-phase current & voltage.
   - Two motor types: **Motor-2** (4-pole, shaft speed = `0.987 / 2 × f0`) and **Motor-4** (2-pole, shaft speed = `0.986 × f0`).
   - 5 healthy variants (`healthy 1`, `healthy 2`, `healthy 3`, `healthy noise`, `new motor`) and 20 fault families.
2. **Mendeley (`mendeley`)** — Cardiff centrifugal pump:
   - **706 windows** (`30` healthy, `676` fault = `95.75%` anomalous), **25 conditions**, `2 kHz`, `1 s` windows, 1 accelerometer. Families: `healthy`, `bearing`, `impeller`, `compound`.
3. **SKAB (`skab`)** — Skoltech Anomaly Benchmark water-pump rig:
   - **4,665 windows** (`3,332` healthy, `28.57%` anomalous), **35 conditions**, `1 Hz` process + vibration RMS, `10 s` windows. Families: `healthy`, `valve_closure`, `leak`, `unbalance`, `fluid_level`, `cavitation`, `temperature`.
4. **UCI Hydraulic (`uci`)** — Hydraulic test rig:
   - **13,230 windows** (`7,326` healthy, `44.63%` anomalous), **144 conditions**, `10 s` windows. Measures internal pump leakage (`0` none, `1` weak, `2` severe).
5. **MathWorks (`mathworks`)** — Multi-speed centrifugal pump runs:
   - **2,500 windows** (`250` healthy, `90.0%` anomalous), **500 conditions**, `10 Hz` process data, `10 s` windows. Families: `healthy`, `wear`, `impeller`, `cavitation`, `sensor_fault`.
6. **KAIST (`kaist`)** — Rotating machine dataset:
   - **4,500 windows** (`540` healthy, `88.0%` anomalous), **45 conditions**, `25.6 kHz`, `1 s` windows, 4 accelerometers + 1 current + thermocouple. Families: `healthy`, `bearing`, `misalignment`, `unbalance`.

---

## 3. Data Preprocessing & Every Single Feature (With Formulas)

Raw sensor data is just thousands of numbers per second. Before the AI can read it, EdgeSense converts each 1-second window into **summary features**.

First, to see which frequencies are vibrating, it removes the average (`x0 = x - mean(x)`), applies a smooth **Hanning window** (to avoid edge glitches), and runs a **Fast Fourier Transform (`rfft`)** to get the Power Spectral Density $P(f) = |\text{rfft}(x_0 \cdot w_{\text{hann}})|^2$. Total power is $P_{\text{tot}} = \sum P + 10^{-12}$, and normalized power is $p_n = P / P_{\text{tot}}$.

### A. The 21 Full Features (`features.py`)
Used by the **Simulated Model (`model.joblib`)**:

#### 10 Vibration Base Features (averaged across the 5 vibration sensors)
1. **`vib_rms`** — $\sqrt{\text{mean}(x^2)}$
   *What it's for:* Overall shaking energy. Higher = louder/stronger vibration.
2. **`vib_peak`** — $\max(|x|)$
   *What it's for:* The single biggest jolt in that second. Also used for the **9.0 g emergency trigger**!
3. **`vib_crest`** — $\text{vib\_peak} / (\text{vib\_rms} + 10^{-12})$
   *What it's for:* "Spikiness." A smooth hum has low crest; sharp bearing clicks have high crest.
4. **`vib_kurtosis`** — `scipy.stats.kurtosis(x)`
   *What it's for:* Measures how "heavy-tailed" or shock-filled the signal is. Great for catching early bearing cracks.
5. **`vib_skew`** — `scipy.stats.skew(x)`
   *What it's for:* Measures if the vibration pushes more in one direction than the other (asymmetry).
6. **`vib_band_low`** — $\sum_{1 \le f < 500} P(f) / P_{\text{tot}}$
   *What it's for:* Share of shaking energy in low frequencies (1–500 Hz), where unbalance and misalignment live.
7. **`vib_band_high`** — $\sum_{500 \le f < 5000} P(f) / P_{\text{tot}}$
   *What it's for:* Share of shaking energy in high frequencies (500–5000 Hz), where bearing damage and cavitation (bubbles popping) live.
8. **`vib_centroid`** — $\sum f \cdot p_n(f)$
   *What it's for:* The "center of gravity" of the frequency spectrum (in Hz). Shifts higher when high-pitched faults appear.
9. **`vib_entropy`** — $-\sum_{p_n > 0} p_n \log_2(p_n) / \log_2(N_{\text{bins}})$
   *What it's for:* How messy/flat vs. tonal the sound is (0 = pure single tone, 1 = pure white noise).
10. **`vib_dom_freq`** — $f[\arg\max P]$
    *What it's for:* The single loudest frequency (in Hz) in that second.

#### 5 Electrical Base Features (from 3-phase motor current & voltage)
11. **`cur_rms`** — $\sqrt{\text{mean}(\text{cur}^2)}$ across all 3 phases
    *What it's for:* Overall electrical current draw (how hard the motor is working).
12. **`cur_unbalance`** — $100 \cdot \max_k |\text{rms}_k - \overline{\text{rms}}| / (\overline{\text{rms}} + 10^{-12})$
    *What it's for:* Percentage difference between the 3 power phases. High = electrical fault or uneven load.
13. **`cur_thd`** — $\sqrt{\sum_{k=2}^{7} P(|f - k f_0| \le 1.5) / P_{\text{fund}}}$ (where $f_0$ is the main power frequency between 15–70 Hz)
    *What it's for:* Current Total Harmonic Distortion—how "dirty" or distorted the electrical wave is.
14. **`cur_sideband_ratio`** — $\sum_{1.5 < |f - f_0| \le 15} P(f) / P_{\text{fund}}$
    *What it's for:* Energy just to the left and right of the main power frequency. Classic sign of a **broken rotor bar**.
15. **`volt_unbalance`** — Same unbalance formula as `cur_unbalance`, applied to the 3 voltage phases
    *What it's for:* Checks if the wall/grid power supply itself is uneven.

#### 6 Extended Features (Speed-aware mechanical & bearing features)
16. **`shaft_hz` ($f_r$)** — `0.98 * f0 / pole_pairs`
    *What it's for:* Estimates how many times per second the pump shaft is actually spinning.
17. **`vib_h1`** — $\sum_{|f - f_r| \le 1.5} P(f) / P_{\text{tot}}$
    *What it's for:* Shaking at `1×` shaft speed (classic sign of **unbalance** or **bent shaft**).
18. **`vib_h2`** — $\sum_{|f - 2f_r| \le 1.5} P(f) / P_{\text{tot}}$
    *What it's for:* Shaking at `2×` shaft speed (classic sign of **misalignment**).
19. **`vib_h3`** — $\sum_{|f - 3f_r| \le 1.5} P(f) / P_{\text{tot}}$
    *What it's for:* Shaking at `3×` shaft speed (classic sign of **mechanical looseness**).
20. **`vib_bpfo_band`** — $\text{band}(3.05 f_r, \pm 4\text{ Hz}) + \text{band}(6.10 f_r, \pm 4\text{ Hz})$
    *What it's for:* Energy at the **outer-race bearing fault** frequencies (1× and 2× BPFO).
21. **`vib_bpfi_band`** — $\text{band}(4.95 f_r, \pm 4\text{ Hz}) + \text{band}(9.90 f_r, \pm 4\text{ Hz})$
    *What it's for:* Energy at the **inner-race bearing fault** frequencies (1× and 2× BPFI).

---

### B. The 96 Features Used by the Real NLN-EMP Model (`model_real.joblib`)
For the real NLN-EMP data, `stream_nln_emp.py` takes:
- All **21** features above, **PLUS**
- **75 per-channel features** (`15` vibration features × `5` individual accelerometers `ch1..ch5`), totaling **96 features**.
- **Normalization (`apply_baseline`)**: Because different motors and speeds naturally shake at different levels, amplitude-dependent features are normalized against a healthy baseline for that `(setup, speed)` pair using the **Robust Z-Score**:
  $$z = \frac{\text{value} - \text{median}_{\text{healthy}}}{\text{IQR}_{\text{healthy}}}$$
  (Scale-free ratios like `vib_crest`, `vib_kurtosis`, `vib_entropy`, etc. are left raw.)

---

### C. Cross-Source Common Features (`common_features.py`)
To compare all 6 real datasets fairly (since Mendeley only records at 2 kHz and SKAB/UCI/MathWorks record process data like pressure/flow):
- **14 `CORE_FEATURES`** (vibration resampled to `2000 Hz`, 0–1 kHz): `core_rms`, `core_peak`, `core_p2p`, `core_crest`, `core_kurtosis`, `core_skew`, `core_shape` ($\text{rms} / \text{mean}|x|$), `core_impulse` ($\text{peak} / \text{mean}|x|$), `core_band_0_200`, `core_band_200_500`, `core_band_500_1000`, `core_entropy`, `core_centroid`, `core_dom_freq`.
- **12 `PROCESS_FEATURES`**: `proc_pressure_mean/std`, `proc_flow_mean/std`, `proc_temp_mean/slope`, `proc_power_mean/std`, plus 4 pump-curve residuals (`proc_head_resid_mean/std`, `proc_torque_resid_mean/std`) comparing actual head/torque against a healthy quadratic curve $y \sim a n^2 + b n Q + c Q^2 + d$.

---

## 4. How the AI Models Are Trained & Tested

- **Algorithm:** **Random Forest Classifier** (`RandomForestClassifier` with `n_estimators=200` decision trees, `class_weight="balanced"`, `random_state=0`). Think of it as 200 independent experts voting on whether a 1-second window is healthy or broken.
- **Decision Threshold:** If `P(anomaly) >= 0.50`, the window is flagged as an **Anomaly**.
- **How they are tested:**
  - **Seen-Conditions CV (`StratifiedKFold(5)`):** Splits windows randomly—the AI has seen examples of that exact fault/speed before.
  - **Unseen-Conditions CV (`GroupKFold(5)` by `condition`):** The strict test! Entire fault/speed combinations are held out so the AI is tested on conditions it has **never** seen.
  - **Held-out Test (`GroupShuffleSplit`, 30% = 6,550 windows):** A final locked-away exam.

---

## 5. Every Single Training Result

### A. Simulated Model Results (`report.json`, `report_base15.json`, `report_no_hum_aug.json`)
| Metric | Full 21 Features + Hum Aug (`report.json`) | Base 15 Features + Hum Aug (`report_base15.json`) | Full 21 Features, NO Hum Aug (`report_no_hum_aug.json`) |
|---|---|---|---|
| **Unseen CV F1 (Precision / Recall)** | **0.9724** (0.9703 / 0.9746) | **0.9667** (0.9661 / 0.9672) | **0.9544** (0.9225 / 0.9886) |
| **Seen CV F1** | **0.9890 ± 0.0010** | **0.9863 ± 0.0013** | **0.9968 ± 0.0004** |
| **Held-out Test F1 (P / R)** | **0.9656** (0.9381 / 0.9946) | **0.9622** (0.9311 / 0.9954) | **0.9564** (0.9175 / 0.9987) |
| **Held-out Confusion (TN/FP/FN/TP)** | 1009 / 341 / 28 / 5172 | 967 / 383 / 24 / 5176 | 883 / 467 / 7 / 5193 |
| **Healthy Noisy Env. False Alarm** | **21.11%** | 24.67% | **99.93%** (catastrophic!) |
| **Clean vs Hum Healthy False Alarm** | 1.61% vs 19.59% | 1.84% vs 22.27% | 1.78% vs 99.93% |
| **Broken Rotor Bar Recall (Unseen)** | **75.67%** | **39.00%** | 100.0% |
| **Bearing Grease Contam. Recall** | 16.00% | 15.00% | 53.33% |
| **Model-Only Inference Latency** | **13.96 ms** / window | 14.41 ms / window | 13.95 ms / window |

*Top 5 most important features in `report.json`:* `cur_thd` (`0.2692`), `vib_band_high` (`0.1191`), `vib_centroid` (`0.0869`), `vib_band_low` (`0.0719`), `vib_h2` (`0.0714`).

### B. Robustness Stress Test (`report_robustness.json`, 600 fresh windows/scenario)
- `clean_healthy`: **1.00%** false alarm
- `inrange_hum_healthy`: **7.67%** false alarm
- `noisy_variant_healthy`: **0.67%** false alarm
- `ood_hum_healthy` (out-of-distribution 60/120/180 Hz hum): **86.17%** false alarm
- `clean_faults`: **98.00%** recall (lowest: Bearing grease contamination `66.7%`)
- `inrange_hum_faults`: **94.83%** recall (lowest: Bearing grease contamination `32.5%`)
- `ood_hum_faults`: **99.83%** recall

### C. Real NLN-EMP Model Results (`report_real.json`, 27,552 windows, 96 features)
- **At Threshold `0.50`:** Precision **0.7687**, Recall **0.9494**, F1 **0.8495**, Healthy False Alarm **50.65%**, Balanced Accuracy **0.7214**.
- **ROC AUC:** **0.8712**.
- **At 90% Recall (Threshold `0.6375`):** Healthy False Alarm drops to **29.80%**.
- **False Alarm by Healthy Variant:** `healthy 1` (`95.47%`), `new motor` (`84.33%`), `healthy noise` (`55.00%`), `healthy 3` (`28.90%`), `healthy 2` (`17.70%`).
- **Lowest Fault Recalls:** `stator short` (`35.89%`), `align angular` (`75.31%`), `soft foot` (`94.35%`); most others `99–100%`.

### D. Cross-Source Comparison (`report_comparison.json`)
- **Does the Simulated model (`S`) work on Real data?**
  No! On NLN-EMP (21 features), `S` gets **0.5000 Balanced Accuracy** and **100.0% Healthy False Alarm** (it flags literally everything as broken). Same on `kaist` and `mendeley` with the 14 core features.
- **Within-Source (`R`) vs. Unseen-Source (`R_unseen_source`) using Core + Process:**
  - `uci`: `0.9842` Bal. Acc → `0.7171` unseen
  - `mathworks`: `0.9473` → `0.4829`
  - `kaist`: `0.9040` → `0.8420`
  - `mendeley`: `0.8493` → `0.4919`
  - `skab`: `0.8333` → `0.5614`
  - `nln`: `0.5304` → `0.4802`

---

## 6. The Edge–Cloud Decision Engine & Services (`edgecloud/`)

### Architecture & Docker
- **`ml_service.py`** (FastAPI on port `8001` locally, `8002` on Azure):
  - `GET /`: Health check returning `status: "ok"`, `location` (`LOCAL_EDGE` or `AZURE_CLOUD`), and model status.
  - `POST /predict`: Accepts features + `model_mode` (`"real"` or `"synthetic"`), loads `model_real.joblib` (`real_96f`) or `model.joblib` (`synthetic_21f`), and returns `is_anomaly` (`confidence >= 0.5`) and `confidence`.
- **`docker-compose.yml` & `start.sh`**:
  - Runs `edge-ml-service` (`edgesense_local_ml`) capped at **0.50 CPU** and **512 MB RAM** on port `8001`.
  - Runs `edgesense-engine` (`decision_engine.py`) with `network_mode: "host"`.
  - `start.sh` checks Azure Cloud (`http://20.204.11.46:8002/`), starts local Docker `edge_ml`, and launches `decision_engine.py`.

### Every Threshold & Routing Rule (`decision_engine.py`)
1. **`EMERGENCY_VIB_THRESHOLD = 9.0` g** (checked against `vib_peak`):
   - **Rule 1 (Critical Emergency):** If `vib_peak >= 9.0` → Route immediately to **`LOCAL_EDGE`** (0 ms WAN lag).
2. **`MAX_LATENCY_THRESHOLD_MS = 100.0` ms** (checked via `NetworkProbe.measure_latency` with `0.5 s` timeout; returns `9999.0` on error/timeout):
   - **Rule 2 (Network Degraded):** Else if `cloud_lat >= 9999.0` or `cloud_lat > 100.0` → Route to **`LOCAL_EDGE`**.
3. **Rule 3 (Primary Default State):**
   - Else → Route to **`AZURE_CLOUD`** (`POST` timeout `0.8 s`).
4. **Automatic Fallback:**
   - If the `AZURE_CLOUD` request fails, it automatically falls back to **`LOCAL_EDGE_FALLBACK`** (`POST` timeout `1.0 s`).
   - *(Note: `decision_engine.py` reads `edge_cpu` via `psutil`, but no CPU/battery/bandwidth threshold is actually enforced in `process_telemetry()`.)*

### Logging & Network Testing
- **`data/decision_events.csv`**: Append-only, file-locked log of every decision (timestamp, all 21 features, `is_anomaly`, `confidence`, `ground_truth`, `processed_by`, `routing_target`, `routing_reason`, `cloud_latency_ms`, `inference_time_ms`, `total_roundtrip_ms`, `data_source`, `model_version`).
- **`data/stream_config.json`**: Stores `{"mode": "real"}` or `"synthetic"`.
- **`test_network_degradation.sh`**: Uses Linux `tc netem` on `lo` to simulate `150ms` delay, `30%` packet loss, or `100ms ± 50ms` jitter to test the `100.0 ms` fallback rule.

---

## 7. Every Tab, Graph, and Control in the Dashboard (`dashboard/`)

The dashboard (`index.html`, `app.js`, `tabs.js`, `server.py`, `adapter.py`) has **4 tabs** plus a global header (Theme switcher: `System`/`Light`/`Dark`, `SIMULATED DISCLAIMER` & `DEPLOYED STATUS` banners, and a `GREEN`/`AMBER`/`RED` Health Banner based on the last 10 SQLite events).

### Tab 1: Live Diagnosis (`#tab-diagnosis`)
1. **Edge–Cloud Live Status:** Engine status badge (`Running (PID ...)` / `Stopped`) + 6 KPI cards (`Local Edge Service`, `Azure Cloud Service`, `Cloud Connectivity`, `Current Processing`, `Recent Cloud Failures`, `Fallback Active`).
2. **Synthetic vs Real Comparison:**
   - Controls: Preset dropdown (4 presets), Window index (`0–20`), Setup dropdown (`motor 2`, `motor 4`, `null`), 12-column CSV upload, `Run Compare`, and `Inspect Waveform & Spectrum`.
   - Shows 3 cards (`Synthetic Model`, `Real NLN-EMP Model`, `Model Agreement`), a **Cross-Source Balanced Accuracy Bar Chart** (`Core 14 vib` vs `All`), a `96 vs 21` comparison table, and a **Balanced Accuracy Heatmap**.
3. **Live Monitor (1 Window/s SSE Replay):**
   - Controls: Preset/CSV, Model (`synthetic`/`real`/`both`), Setup, `Start Replay` / `Stop`.
   - **Line Chart:** Plots the last 30 windows of `Confidence P(anomaly)` (`0–1`) with a red dashed `0.50` threshold line and shaded danger band above `0.50`.
4. **"Why Flagged?" Robust Z-Scores:**
   - Toggle (`Synthetic` vs `Real`) + **Horizontal Bar Chart** of all 21 features sorted by `|z|` (top 3 in red with `★`, other positive in amber, negative in teal).
5. **Vibration Waveform & Spectrum:**
   - Channel selector (`mean(ch1..ch5)`, `ch1..ch5`).
   - **Left Chart:** 1-second time-domain waveform (`Time (s)` vs `Acceleration (g)`).
   - **Right Chart:** FFT Power Spectrum (`0–2000 Hz`) with dashed vertical markers at `1x shaft_hz`, `2x shaft_hz`, `BPFO (3.05x)`, and `BPFI (4.95x)`.
6. **Alerts & Event History (SQLite):**
   - Active alerts table with `Acknowledge` buttons, **Routing Counts Bar Chart**, and **Latency Line Chart** (`Inference ms` vs `Total RTT ms`).

### Tab 2: Edge–Cloud Monitoring (`#tab-edgecloud`)
Polls `/api/edgecloud/*` every 2 seconds:
1. **Controls:** Engine/data-source/mode badges, Mode selector (`real` vs `synthetic`), `Start Stream` / `Stop Stream` buttons.
2. **Service Health (6 KPIs), Routing Statistics (5 KPIs), Performance Metrics (5 KPIs).**
3. **9 Live Telemetry Charts:**
   - `Confidence` line chart (with `0.50` red danger band)
   - `Why Flagged?` 21-feature z-score horizontal bar chart
   - `Routing Distribution` bar chart (`Local Edge` vs `Azure Cloud`)
   - `Anomaly Distribution` bar chart (`Normal` vs `Anomaly`)
   - `Cloud Latency (ms)` line chart
   - `Total Roundtrip (ms)` line chart
   - `Inference Time` bar chart (`Edge Inf` vs `Cloud Inf`)
   - `Anomaly Activity` binary (`0/1`) line chart
   - `Routing Target` binary (`1` = Cloud, `0` = Edge) line chart
4. **Live Pump Health Metrics:** **21 rolling mini line charts** (latest 60 windows) grouped into `Vibration` (10), `Electrical` (5), and `Mechanical and Bearing` (6).
5. **System Alerts** table (with `Acknowledge`) & **Live Prediction Feed** table (newest 50 rows).

### Tab 3: Model Evaluation (`#tab-evaluation`)
1. **Headline KPIs:** Real NLN-EMP (ROC AUC, Balanced Accuracy, Fault Recall, Healthy FA, F1), NLN-EMP Archive Layout Facts + Operating Points filter table, and Simulated Model KPIs.
2. **Fault Recall by Family:** Toggle (`Real NLN-EMP` vs `SIMULATED`) + horizontal bar chart with a `0.900 ref` dashed line (bars `< 0.9` in red).
3. **False Alarms by Healthy Variant:** Bar chart of false-alarm share per healthy session (`>= 0.5` in red).
4. **Threshold Trade-off:** 3 KPI cards + grouped bar chart comparing `Fault recall` vs `Healthy false alarm` across thresholds (`0.5` vs `0.6375`).
5. **Robustness Stress Test:** Two horizontal bar charts (`In-range` vs `Out-of-distribution`) from `report_robustness.json`.
6. **Hum Augmentation Trade-off:** Grouped bar chart comparing `With hum aug` vs `No hum aug`.
7. **Model Details:** Toggle (`96 features` vs `21 features`) + confusion matrix KPIs + color-coded **Feature Importance** horizontal bar chart.
8. **SIMULATED Held-Out Windows:** Searchable, sortable 40-row table from `sample_predictions.csv` with `Errors only` filter and inline probability bars.

### Tab 4: System & Limits (`#tab-system`)
1. **Edge–Cloud Routing Rules:** 6 constant cards (`9.0 g`, `100.0 ms`, `0.5 s`, `0.8 s`, `1.0 s`, `9999 ms`), routing rules table, and an **Interactive Rule Check** (`vib_peak` slider `0–12`, `cloud_lat` slider `5–250`, `probe_fail` & `cloud_fail` checkboxes) that highlights the active rule live.
2. **Latency Budget & Container Limits:** 4 KPI cards + horizontal stacked bar chart (`Feature extraction` + `Model-only inference`, `0–105 ms`).
3. **Decision-Event Schema:** Toggle (`Synthetic replay event` vs `Real sensor event`) + JSON preview + 12-field schema table.
4. **Known Limits & Weaknesses:** Collapsible 11-card grid documenting model, data, and deployment limitations.
