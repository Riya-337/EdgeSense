# EdgeSense Complete Project Guide

This guide describes the repository as it exists on disk. It is grounded in the source code, shipped joblib artifacts, JSON reports, CSV files, Docker configuration, shell scripts, and dashboard implementation in this workspace. It intentionally separates three different claims:

- **SIMULATED**: computer-generated vibration and electrical telemetry.
- **REAL**: measurements from the NLN-EMP archive or the other real datasets described in the repository.
- **Hybrid live mode**: clean rows replayed from `edgesense_ml/simulated_features.csv`, replicated and normalized for the genuine `model_real.joblib` 96-feature model, while the current row is still labeled `real_model_sim_stream`.

## 1. Repository Map and Architecture Overview

### 1.1 Complete source directory tree

```text
EdgeSense/
├── .dockerignore
├── .gitignore
├── LICENSE
├── requirements.txt
├── commands_to_execute.txt
├── EDGESENSE_COMPLETE_PROJECT_GUIDE.md
├── edgesense-cloud-new.tar                 # packaged Azure/cloud image archive present in workspace
├── venv/                                  # local Python virtual environment, generated locally
├── .pytest_cache/                         # pytest cache, generated locally
├── data/
│   ├── .decision_engine.lock
│   ├── .decision_engine.pid
│   ├── decision_events.csv
│   └── stream_config.json
├── edgecloud/
│   ├── cloudkey.pem                       # SSH private key for Azure access; secret material
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── ml_service.py
│   ├── decision_engine.py
│   ├── readme_md.md
│   ├── requirements.txt
│   ├── start.sh
│   ├── test_network_degradation.sh
│   └── test_prediction_event.py
├── dashboard/
│   ├── README.md
│   ├── adapter.py
│   ├── app.js
│   ├── index.html
│   ├── requirements.txt
│   ├── server.py
│   ├── style.css
│   ├── tabs.js
│   ├── test_edgecloud_monitoring.py
│   ├── test_server.py
│   └── data/
│       └── edgesense.db
└── edgesense_ml/
    ├── README.md
    ├── README_REAL_DATA.md
    ├── bench_features.py
    ├── build_dataset.py
    ├── common_features.py
    ├── compare_models.py
    ├── comparison.md
    ├── evaluate_robustness.py
    ├── features.py
    ├── make_demo_raw_files.py
    ├── model.joblib
    ├── model_real.joblib
    ├── nln_emp_index.json
    ├── nln_emp_measurement_overview.csv
    ├── predict.py
    ├── real_sources.py
    ├── report.json
    ├── report_base15.json
    ├── report_comparison.json
    ├── report_no_hum_aug.json
    ├── report_real.json
    ├── report_robustness.json
    ├── requirements.txt
    ├── sample_predictions.csv
    ├── simulate_dataset.py
    ├── simulated_features.csv
    ├── stream_nln_emp.py
    ├── test_pipeline.py
    ├── train.py
    ├── train_real.py
    └── data/
        └── nln_real/
            ├── electric_windows.csv
            └── vibration_windows.csv
```

No `.pdf`, `.docx`, `.pptx`, or paper manuscript file is present in the repository. The paper/Dataset references are in READMEs, source comments, and measurement metadata. `nln_emp_index.json` contains archive layout facts, not a downloaded 20.8 GB archive.

### 1.1.1 Generated and runtime files

The workspace also contains generated/local directories and caches:

- `venv/` and all installed package files: local virtual environment, not project source or deployment requirements.
- `.pytest_cache/`: pytest discovery/cache state.
- `dashboard/__pycache__/`, `edgecloud/__pycache__/`, and `edgesense_ml/__pycache__/`: compiled Python bytecode caches.
- `.pytest_cache/v/cache/lastfailed` and `.pytest_cache/v/cache/nodeids`: pytest cache records.
- `data/.decision_engine.lock` and `data/.decision_engine.pid`: live engine lock/PID files.
- `dashboard/data/edgesense.db`: live SQLite state.
- `edgesense-cloud-new.tar`: packaged cloud image archive.

These generated artifacts are not imported as source. Application source and deployment behavior are controlled by the files and directories enumerated below.

### 1.2 File-by-file responsibility

#### Repository root

| File | Responsibility |
|---|---|
| `.dockerignore` | Excludes files from Docker build context. |
| `.gitignore` | Excludes local/generated Git content. |
| `LICENSE` | Repository software license. |
| `requirements.txt` | Combined pinned/mostly pinned workspace dependencies: FastAPI, joblib, NumPy, pandas, psutil, Pydantic, pytest, requests, scikit-learn, SciPy, uvicorn, and nptdms. |
| `commands_to_execute.txt` | Four-terminal Linux and Windows/WSL startup and verification playbook. |
| `edgesense-cloud-new.tar` | 171,529,216-byte packaged cloud image/archive found in the repository root. It is deployment material, not source read by the live Python services. |
| `venv/` | Local Python virtual environment; generated runtime state, not application source. |
| `.pytest_cache/` | Local pytest cache; generated runtime state. |

#### `edgecloud/`

| File | Responsibility |
|---|---|
| `Dockerfile` | Python 3.13 slim image; copies both models, the synthetic CSV, ML service, requirements, and decision engine into `/app`; exposes 8001/8002. |
| `docker-compose.yml` | Defines `edge-ml-service` and `edgesense-engine`; local container name is `edgesense_local_ml`; 0.50 CPU/512 MB limits; host networking for the engine. |
| `ml_service.py` | FastAPI model server. Loads both joblib bundles, validates feature payloads, normalizes real features if needed, calls `predict_proba`, and reports `model_version`. |
| `decision_engine.py` | Main live replay/orchestration process. Loads real-model baselines, replicates 21 shared values into 96 features, probes cloud, applies routing rules, calls one endpoint, and writes CSV/optional JSON events. |
| `readme_md.md` | Architecture, thresholds, deployment, API contract, launch examples, and known limits. |
| `requirements.txt` | Service dependencies, including versions for NumPy/pandas/scikit-learn used by the Docker payload. |
| `start.sh` | Checks Azure, rebuilds/restarts a named local `edge_ml` container, and then launches the decision engine. |
| `test_network_degradation.sh` | Interactive `tc netem` menu for loopback latency, packet loss, jitter, checking, and clearing rules. |
| `test_prediction_event.py` | Unit tests for 96-feature payload construction, normalization, finite values, synthetic compatibility, and routing/error event shape. |
| `cloudkey.pem` | Azure VM SSH private key. It is a secret and must not be committed or shared. |

#### `dashboard/`

| File | Responsibility |
|---|---|
| `server.py` | FastAPI server on port 8000, dashboard asset routes, prediction/replay routes, SQLite persistence, edge-cloud CSV reads, health checks, and stream process control. |
| `adapter.py` | Loads artifacts, extracts 21-feature synthetic windows, builds 96 real features from raw 20 kHz windows, applies baselines, generates presets, and builds spectrum payloads. |
| `index.html` | Four-tab HTML structure and all dashboard panels. |
| `app.js` | Main Chart.js UI behavior: compare, replay, z-scores, spectrum, history, alerts, KPIs, and evaluation charts. |
| `tabs.js` | Tab switching, URL hash handling, localStorage tab persistence, arrow-key navigation, and chart resize after panel activation. |
| `style.css` | Complete dashboard and responsive visual styling. |
| `server.py` / SQLite | `dashboard/data/edgesense.db` stores `events` and `alerts`. |
| `test_server.py` | Endpoint and dashboard behavior tests. |
| `test_edgecloud_monitoring.py` | Edge-cloud CSV, summary, and health endpoint tests. |
| `README.md` | Dashboard setup and route documentation. |
| `requirements.txt` | Dashboard runtime and test dependencies. |
| `data/edgesense.db` | SQLite event/alert database created and maintained by FastAPI. |

#### `edgesense_ml/`

| File | Responsibility |
|---|---|
| `features.py` | 20 kHz, one-second 21-feature extraction for five accelerometers, three current channels, and three voltage channels. |
| `common_features.py` | Cross-dataset 14-feature core vibration set and 12 process feature names/residual definitions. |
| `simulate_dataset.py` | Deterministic physics-inspired synthetic 20 kHz signal generation and 22,500-row 21-feature CSV. |
| `train.py` | Synthetic 21-feature training, cross-validation, held-out test, sample export, Random Forest fitting, and report generation. |
| `build_dataset.py` | Walk an NLN-EMP-style raw tree, split windows, and extract features. |
| `stream_nln_emp.py` | Streams and decodes the 4TU NLN-EMP archive by HTTP range requests, processes electrical/vibration channels, and merges condition windows. |
| `train_real.py` | Real 96-feature Random Forest training, operating-point baseline normalization, condition-grouped GroupKFold(5), and artifact/report generation. |
| `real_sources.py` | Loads and combines all six real sources into one shared schema. |
| `compare_models.py` | Compares synthetic, real, and combined training across full/core/all feature modes and leave-one-source-out settings. |
| `evaluate_robustness.py` | Fresh-seed synthetic robustness scenarios, in-range hum, and OOD hum. |
| `predict.py` | Standalone raw-signal prediction/example using `features.py`. |
| `bench_features.py` | Measures feature extraction/prediction per window. |
| `make_demo_raw_files.py` | Creates small demonstration raw input files for dashboard testing. |
| `test_pipeline.py` | Unit tests for feature dimensions and extraction behavior. |
| `model.joblib` | Synthetic-trained 21-feature bundle. Size on disk: 15,735,103 bytes. |
| `model_real.joblib` | Real-trained 96-feature bundle with baseline and scale-free metadata. Size: 16,931,599 bytes. |
| `simulated_features.csv` | 22,500 generated rows and 21 feature columns plus metadata. |
| `report.json` | Synthetic held-out and cross-validation metrics. |
| `report_real.json` | Real 96-feature NLN-EMP metrics. |
| `report_comparison.json` | Synthetic vs real vs combined cross-source benchmark. |
| `report_base15.json` | 15-feature synthetic report. |
| `report_no_hum_aug.json` | Synthetic report without hum augmentation. |
| `report_robustness.json` | Fresh synthetic robustness stress test. |
| `comparison.md` | Human-readable benchmark table generated by `compare_models.py`. |
| `sample_predictions.csv` | 40 sampled held-out synthetic window predictions. |
| `nln_emp_index.json` | 129,195-byte outer/inner 7z layout index for streamed archive reading. |
| `nln_emp_measurement_overview.csv` | 118 data rows of operating-point and condition metadata. |
| `nln_emp_index.json` also records an outer pack size of 20,797,936,891 bytes and 18 inner/block properties in the index structure. |
| `data/nln_real/electric_windows.csv` | 6,945 data lines of streamed electrical window extraction currently present. |
| `data/nln_real/vibration_windows.csv` | Header-only/currently no data rows in this workspace snapshot. |
| `data/nln_stream.log` | 77-line streamed-condition progress log currently in the workspace; it is evidence of partial/streamed NLN-EMP processing, not the full raw archive. |

#### `data/`

| File | Responsibility |
|---|---|
| `stream_config.json` | Persists dashboard mode as `{"mode":"real"}` or `{"mode":"synthetic"}`. |
| `decision_events.csv` | 33-column append-only decision-engine event log. It is the dashboard's live source and currently contains 12,310 CSV data rows in the measured workspace snapshot (header plus 12,310 rows). |
| `.decision_engine.lock` | Advisory `flock` lock file; stores the running decision-engine PID while locked. |
| `.decision_engine.pid` | Fallback PID file written by the dashboard's stream start endpoint. |

### 1.3 Network and process topology

```text
Browser
  └─ http://127.0.0.1:8000/dashboard/
       └─ dashboard.server FastAPI
            ├─ SQLite: dashboard/data/edgesense.db
            ├─ CSV: data/decision_events.csv
            └─ configured ML endpoints

edgecloud/decision_engine.py
  ├─ reads: edgesense_ml/simulated_features.csv or --source CSV
  ├─ local endpoint default: http://localhost:8001/predict
  ├─ cloud endpoint default: http://20.204.11.46:8002/predict
  ├─ writes: data/decision_events.csv
  └─ optional JSON: EDGESENSE_EVENT_LOG

Local Docker host
  └─ edgesense_local_ml
       ├─ port 8001 host -> 8001 container
       ├─ SERVICE_LOCATION=LOCAL_EDGE
       ├─ GET /
       └─ POST /predict

Azure VM: cloudvm@20.204.11.46
  └─ cloud_ml_new or another container name
       ├─ port 8002 host -> 8002 container
       ├─ SERVICE_LOCATION=AZURE_CLOUD
       ├─ GET /
       └─ POST /predict
```

Ports:

- Dashboard: `127.0.0.1:8000`, public `/dashboard/` URL `http://localhost:8000/dashboard/`.
- Local Edge ML: `0.0.0.0:8001` in the container, normally `http://localhost:8001` from the host.
- Azure Cloud ML: `0.0.0.0:8002` in the container and VM, `http://20.204.11.46:8002` from the local shell.
- Decision engine: no listening port; it is an outbound HTTP client and CPU/network probe process.

## 2. End-to-End Live Execution Workflow

### 2.1 One-window lifecycle

1. `decision_engine.py` opens the source CSV. The default is `edgesense_ml/simulated_features.csv`, and `--source` may replace it. If `--loop` is set, the row index wraps with modulo; otherwise it stops after the file or `--limit` count.
2. The CSV row contains 21 shared features and metadata (`label`, `fault`, `severity`, `speed`, `condition`, `hum`). The 21 feature values are parsed as floats; metadata is not sent as model features.
3. `real_model_sim_payload()` creates the raw 21-feature mapping and 96-feature payload:
   - first 21 values are the real-model's shared names;
   - 75 channel values are generated by repeating the five vibration 15-descriptor groups across `ch1` through `ch5`;
   - for the live hybrid mode, each channel is initialized from the corresponding synthetic shared vibration descriptor.
4. The payload is normalized for `(Motor-2, 75)` by default. The artifact's baseline is checked first for that operating point. If unavailable, the engine falls back to the first baseline key in the artifact. Other keys in the artifact are `(Motor-2,50)`, `(Motor-2,100)`, and `(Motor-4,70)`.
5. For each 96-feature name:

$$z = \frac{x - median}{IQR}$$

with `IQR = Q75 - Q25`. If IQR is zero, the denominator is `abs(median) + 1e-12`. Scale-free names in the bundle are `core_*` names, not names in the 96-feature vector, so no effective 96-feature name is excluded from normalization in the normal current bundle. Conceptually, `train_real.py` excludes its imported `SCALE_FREE` set, and the bundle stores that exact set.
6. `EdgeSenseDecisionEngine.inspect_system()` obtains host CPU via `psutil.cpu_percent(interval=None)` and measures cloud health latency by replacing `/predict` with `/` and requesting that URL.
7. Routing is cloud-first:
   - `vib_peak >= 9.0`: route locally.
   - cloud health probe returns sentinel `9999.0` or latency `>100.0 ms`: route locally.
   - otherwise: route to Azure.
   - a POST failure or timeout to Azure returns to local fallback.
   - if both targets fail, emit `processed_by: ERROR` and still append the event.
8. The selected service validates the 96 names and finite values. In real mode, because `features_normalized=true`, it sends the row directly to the model without normalizing again. In synthetic mode, it would use 21 raw features.
9. Random Forest `predict_proba` yields `P(anomaly)`; `is_anomaly` is true if probability is at least `0.5`. The return includes `processed_by`, `model`, `model_version`, confidence, and inference milliseconds.
10. The engine constructs an event and appends to `data/decision_events.csv` using `DictWriter` plus an exclusive `flock` around writing. It also writes a JSON line if `EDGESENSE_EVENT_LOG` is set.
11. Dashboard edge-cloud routes read the CSV under shared locks and poll every 2 seconds; the UI updates service health, KPIs, charts, metrics, alerts, and latest prediction feed.

### 2.2 Raw 4TU streaming mode

`stream_nln_emp.py` does not require a 20.8 GB extraction on disk. It reads `nln_emp_index.json`, decodes the outer and inner LZMA2 archive streams, and performs bounded HTTP range requests. Defaults use six workers. `--workers 12` is discouraged because 4TU may return HTTP 429.

The real archive layout is:

```text
Dataset/Dataset.7z
  {Electric|Vibration}/
    {Motor-2|Motor-4}/
      {50|75|100|70}/
        <condition>/
          <Modality>_<Motor>_<speed>_time-<condition>-chN.csv
```

Electrical files arrive before vibration blocks in the stream. The stream tracks the median fundamental frequency `f0` for a setup/speed/condition and uses it for each matched vibration window.

- One electric file per channel: expected 6 channels, 10 repeated recordings per channel, 15-second records.
- One vibration file per channel: expected 5 channels, 10 repeated recordings per channel, 12-second records.
- Window size is 20,000 samples (1 second).
- `process()` extracts electrical features and vibration 15-descriptor sets.
- `merge()` pairs random vibration/electrical windows within the same condition because the modalities are not synchronized. It uses a seeded NumPy RNG (`seed=0`).
- It writes `electric_windows.csv`, `vibration_windows.csv`, and merges to `nln_features.csv` if run with the merge step.

The workspace currently has a partial/streamed electric file and a header-only vibration file, not a complete `nln_features.csv`. The live hybrid mode does not depend on those files.

## 3. Synthetic vs Real Data and Models

| Attribute | Legacy synthetic | Real NLN-EMP model | Hybrid live mode |
|---|---|---|---|
| Artifact | `model.joblib` | `model_real.joblib` | `model_real.joblib` |
| Model version | `synthetic_21f` | `real_96f` | `real_96f` |
| Input data | 21 simulated features | 96 real-derived features | 21 simulated/shared values replicated to 96 |
| Normalization | None in the service | `(setup,speed)` median/IQR baseline | `(Motor-2,75)` default, artifact baseline |
| Training rows | 22,500 synthetic | 27,552 real NLN-EMP windows | Not a separate training model |
| Ground truth | Synthetic `label/fault/...` metadata | Recording condition/fault for evaluation | Source row metadata remains ground-truth tag |
| Live data source tag | `synthetic` | `real` or dashboard replay | `real_model_sim_stream` |
| Intended use | Synthetic demonstration/comparison | Real-data evaluation and default live real artifact | Demonstration without raw 20.8 GB runtime archive |

### 3.1 Why the synthetic pipeline reached about random chance

The synthetic generator has a random shared 1-second pump base and adds fault signatures, but for cross-source transfer it does not reproduce the session, mounting, sensor, and mechanical distributions of real rigs. In `report_comparison.json`, synthetic-only full-feature model `S` scored 0.50 balanced accuracy on NLN-EMP: it flagged all 9,936 healthy windows as faults and reached only 50% balanced accuracy because recall was 100% and healthy specificity was 0%.

The synthetic 21-feature model is a valid stress-test artifact, but it is not an honest production real-pump detector. The dashboard therefore labels it `SIMULATED` and retains it only for comparison and demonstration.

### 3.2 Real model

The real model is trained on 27,552 NLN-EMP windows, 114 conditions. It uses 96 features: 21 shared model features plus 75 per-channel features. At fixed 0.5 probability threshold:

- precision `0.7687`
- recall `0.9494`
- F1 `0.8495`
- healthy false alarm `0.5065`
- balanced accuracy `0.7214`
- ROC AUC `0.8712`

At a threshold of `0.6375`, the reported operating point keeps 90% fault recall and reduces healthy false alarm to `0.2980`.

### 3.3 Hybrid live mode

The dashboard and decision engine replay clean 21-feature rows from `simulated_features.csv`, replicate the shared vibration descriptors to five channels, and normalize against the real NLN-EMP healthy baseline. This makes the live window score by `model_real.joblib`, but it does not mean the live row is a real physical pump recording.

The live payload is marked `real_model_sim_stream` and `model_version` is `real_96f`. The synthetic fault metadata remains available as a demo ground-truth label.

## 4. Complete Dataset Inventory

The six source window counts sum exactly to:

$$27,552 + 13,230 + 4,665 + 4,500 + 2,500 + 706 = 53,153$$

### 4.1 NLN-EMP

- Source: University of Twente / Royal Netherlands Navy.
- 27,552 windows.
- 114 conditions.
- 11 sensors: five accelerometers, three phase currents, three phase voltages.
- 20 kHz acquisition.
- 1-second non-overlapping windowing.
- Motors: `Motor-2` and `Motor-4`.
- Operating point speeds: 50, 70, 75, and 100 percent as present in the archive metadata/artifact baselines.
- Vibration and electrical recordings are not synchronized, so `stream_nln_emp.py` pairs them randomly within the same condition.
- It is the only source in `real_sources.py` that can contribute the 21 NLN full feature set.
- `motor 2` is a 4-pole setup; `motor 4` is a 2-pole setup.
- `meta_rpm`, `meta_pressure_bar`, and `meta_flow_m3h` are condition metadata, not model features.

### 4.2 UCI Hydraulic Systems

- 13,230 windows.
- 60-second cycles split into 10-second windows; 1-100 Hz process channels and 1 Hz RMS vibration.
- Signals include pressure, flow, temperature, motor power derived from current x voltage, and vibration RMS.
- Pump leakage is labeled weak/severe by profile column `pump`.
- Cooler, valve, and accumulator states create nuisance condition variation.

### 4.3 SKAB

- 4,665 windows.
- Skoltech water-pump rig; 1 Hz telemetry.
- Uses 10-second windows.
- A window is anomalous if any sample in the window has `anomaly > 0`.
- Core features include mean vibration RMS and process pressure/flow/temperature/power summaries.

### 4.4 KAIST

- 4,500 windows.
- 45 conditions and 0/2/4 Nm load levels.
- Four accelerometers at 25.6 kHz.
- One current phase and thermocouple.
- It cannot fill a complete 21-feature 20 kHz vector because a 3-phase current/voltage set is missing.
- Cross-source group is `kaist/<load>` so one complete load and healthy run are held out together.

### 4.5 MathWorks Centrifugal Pump

- 2,500 windows.
- 500 conditions.
- 10 Hz speed, head, discharge/flow, motor and pump torque.
- Ten modes, including healthy, clearance gap wear, deposits, abrasive wear, broken blade, cavitation, and sensor faults.
- Healthy pump-curve residuals are fit for head and torque using affine terms $n^2$, $nQ$, $Q^2$, and intercept.

### 4.6 Mendeley/Cardiff

- 706 windows.
- 25 conditions.
- 24 `.xlsx` files.
- One single-axis accelerometer at 2 kHz.
- One healthy recording is split into two held-out halves because only one healthy recording exists.
- Fault families include healthy, bearing, impeller, and compound faults.

### 4.7 Benchmark table from `report_comparison.json`

The table is a complete compact transcription of within-dataset and leave-one-source-out/all-real cross-dataset results.

| Feature experiment | Source | R within/source | R unseen source | S+R within/source | S+R unseen source | S |
|---|---|---|---|---|---|---|
| Full 21 | NLN | bal 0.6401, recall 0.9289, F/A 0.6487 | not reported | bal 0.6154, recall 0.9377, F/A 0.7069 | not reported | bal 0.5000, recall 1.0000, F/A 1.0000 |
| Core 14 | KAIST | bal 0.5063, recall 0.9904, F/A 0.9778 | bal 0.4968, recall 0.9899, F/A 0.9963 | bal 0.5064, recall 0.9924, F/A 0.9796 | bal 0.5000, recall 1.0000, F/A 1.0000 | bal 0.5000, recall 1.0000, F/A 1.0000 |
| Core 14 | Mendeley | bal 0.8667, recall 1.0000, F/A 0.2667 | bal 0.4970, recall 0.9941, F/A 1.0000 | bal 0.8500, recall 1.0000, F/A 0.3000 | bal 0.4993, recall 0.9985, F/A 1.0000 | bal 0.5000, recall 1.0000, F/A 1.0000 |
| Core 14 | NLN | bal 0.5206, recall 0.8767, F/A 0.8354 | bal 0.4909, recall 0.8933, F/A 0.9115 | bal 0.5233, recall 0.8795, F/A 0.8328 | bal 0.5000, recall 1.0000, F/A 1.0000 | bal 0.5000, recall 1.0000, F/A 1.0000 |
| All core + process | KAIST | bal 0.9040, recall 0.9043, F/A 0.0963 | bal 0.8420, recall 0.9563, F/A 0.2722 | n/a (no synthetic process data) | n/a | n/a |
| All core + process | MathWorks | bal 0.9473, recall 0.9987, F/A 0.1040 | bal 0.4829, recall 0.2538, F/A 0.2880 | n/a | n/a | n/a |
| All core + process | Mendeley | bal 0.8493, recall 0.9985, F/A 0.3000 | bal 0.4919, recall 0.9837, F/A 1.0000 | n/a | n/a | n/a |
| All core + process | NLN | bal 0.5304, recall 0.8718, F/A 0.8109 | bal 0.4802, recall 0.7591, F/A 0.7987 | n/a | n/a | n/a |
| All core + process | SKAB | bal 0.8333, recall 0.6924, F/A 0.0258 | bal 0.5614, recall 0.4659, F/A 0.3430 | n/a | n/a | n/a |
| All core + process | UCI | bal 0.9842, recall 0.9895, F/A 0.0212 | bal 0.7171, recall 0.9273, F/A 0.4932 | n/a | n/a | n/a |

Here `S` is simulated only, `R` real only, `S+R` both, and `unseen_source` means the test rig was absent from training. False alarm is the healthy fraction predicted anomalous. Balanced accuracy is:

$$BalancedAcc = \frac{FaultRecall + (1 - HealthyFalseAlarm)}{2}$$

`model_real.joblib` remains NLN-EMP based because that source uniquely supplies five 20 kHz accelerometers plus three current and three voltage channels. `compare_models.py` is the separate cross-rig study, not a reason to replace the deployment model with the smaller process/core models.

## 5. Complete Feature Engineering Dictionary

### 5.1 All 21 shared features

All one-second windows use $F_s=20,000$ Hz and 20,000 samples. Vibration arrays are five channels and electrical arrays are three current plus three voltage channels.

| Feature | Exact formula or extraction | Physical meaning | Fault signature |
|---|---|---|---|
| `vib_rms` | $\sqrt{mean(x^2)}$, then mean over five channels | Overall vibration energy | General looseness, cavitation, misalignment, mechanical deterioration |
| `vib_peak` | $max(|x|)$, then mean over channels | Highest single absolute acceleration excursion | Impacts, bearing damage, cavitation, emergency threshold input |
| `vib_crest` | `vib_peak / (vib_rms + 1e-12)` | Peakiness relative to RMS | Repeating impacts and bearing defects; high crest factor with impulsive faults |
| `vib_kurtosis` | SciPy `stats.kurtosis(x)` per channel, averaged | Tail/heaviness of amplitude distribution | Impacting faults such as bearings and cavitation |
| `vib_skew` | SciPy `stats.skew(x)` per channel, averaged | Distribution asymmetry | Rub, nonlinear impacts, asymmetric looseness/shaft behavior |
| `vib_band_low` | $PSD(1\ldots500)/totalPSD$ | 1-500 Hz vibration fraction | 1x/2x shaft speed, unbalance, misalignment, soft foot |
| `vib_band_high` | $PSD(500\ldots5000)/totalPSD$ | 500-5000 Hz fraction | Resonance, bearing impacts, blade/cavitation activity |
| `vib_centroid` | $\sum(f P_n)/\sum P_n$ | Frequency-mass center | Energy shifting toward higher frequencies in bearing/cavitation faults |
| `vib_entropy` | $-(\sum P_n log_2P_n)/log_2(N)$ over normalized PSD | Spectral concentration/diversity | Broadband excitation lowers concentration; tonal faults can lower entropy differently |
| `vib_dom_freq` | Frequency at maximum FFT PSD | Strongest spectral line | Shaft/line frequency or harmonic dominance |
| `cur_rms` | $sqrt(mean(cur^2))$, averaged electrical extraction over 3 phases | Motor current load/ampere level | Load changes, unbalance, rotor/stator faults |
| `cur_unbalance` | $100 max(|rms_phase-rms_mean|)/(rms_mean+eps)$ | Phase RMS difference | Supply/motor unbalance, broken rotor/stator imbalance |
| `cur_thd` | Mean per phase harmonic/fundamental magnitude for harmonics 2-7 | Current harmonic distortion | Rotor bar, stator winding, inverter or supply distortion |
| `cur_thd` band method | Fundamental window around detected 15-70 Hz spectral peak, ±1.5 Hz; harmonics k=2...7 | | |
| `cur_sideband_ratio` | Sideband PSD divided by fundamental PSD, with sideband 1.5-15 Hz away | Rotational sidebands around supply fundamental | Broken rotor bar and mechanical-electrical modulation |
| `volt_unbalance` | $100 max(|rms_phase-rms_mean|)/(rms_mean+eps)$ | Voltage phase imbalance | Supply voltage asymmetry, external electrical faults |
| `shaft_hz` | `0.98 * f0 / pole_pairs`; `pole_pairs=1` for a 2-pole motor, `2` for a 4-pole motor | Estimated shaft rotation frequency | Wrong setup/pole pairing misplaces all harmonics and bearing bands |
| `vib_h1` | PSD at `shaft_hz ±1.5 Hz` | 1x shaft frequency energy | Unbalance, bent shaft, misalignment, loose foot |
| `vib_h2` | PSD at `2*shaft_hz ±1.5 Hz` | 2x shaft frequency energy | Misalignment, bent shaft, mechanical looseness |
| `vib_h3` | PSD at `3*shaft_hz ±1.5 Hz` | 3x shaft frequency energy | Coupling/looseness-related harmonics |
| `vib_bpfo_band` | PSD at `3.05*shaft_hz ±4 Hz` plus `2*3.05*shaft_hz ±4 Hz` | Textbook outer-race bearing defect band | Bearing outer-race impact patterns |
| `vib_bpfi_band` | PSD at `4.95*shaft_hz ±4 Hz` plus `2*4.95*shaft_hz ±4 Hz` | Textbook inner-race bearing defect band | Bearing inner-race impact patterns |

FFT convention: vibration time samples are detrended, multiplied by a Hann window, and transformed with `np.fft.rfft`; PSD is proportional to absolute FFT magnitude squared.

### 5.2 75 per-channel features

The 15 vibration descriptors stored per accelerometer are:

```text
vib_rms
vib_peak
vib_crest
vib_kurtosis
vib_skew
vib_band_low
vib_band_high
vib_centroid
vib_entropy
vib_dom_freq
vib_h1
vib_h2
vib_h3
vib_bpfo_band
vib_bpfi_band
```

For each channel $k \in 1,2,3,4,5$:

$$feature_k = descriptor(channel_k)$$

This yields 5 x 15 = 75 names:

```text
ch1_vib_rms ... ch1_vib_bpfi_band
ch2_vib_rms ... ch2_vib_bpfi_band
ch3_vib_rms ... ch3_vib_bpfi_band
ch4_vib_rms ... ch4_vib_bpfi_band
ch5_vib_rms ... ch5_vib_bpfi_band
```

`stream_nln_emp.process()` first computes per-channel `_vib_channel(c, fr, True)`, producing 15 values (10 shared vibration descriptors plus five harmonic/bearing descriptors). It also computes the mean of those vectors. The 96-feature row is assembled as:

```text
FEATURE_NAMES[21]
+ per_ch[75]
```

For dashboard raw replay, `_vib_channel` and `_electrical` are executed on a raw 1-second window. In the hybrid simulated-row engine, `ch{k}_{descriptor}` is initialized from the corresponding source 21-feature value instead of reading raw physical channel samples.

## 6. Model Training, Baseline, and Evaluation Pipeline

### 6.1 Synthetic pipeline

- Raw signal: 20 kHz for 1-second windows.
- Five synthetic acceleration channels, three current channels, three voltage channels.
- 22,500 windows and 183 conditions.
- Fault/severity/speed combinations: generated from `FAULTS`, 100 windows per fault/severity/speed in the default command.
- Healthy variants: 450 windows per variant/speed in the default command.
- Hum probability: 25% across classes with 50/100/150/200 Hz tones plus broadband noise.
- Random Forest: 200 estimators, balanced class weights, `n_jobs=-1`, `random_state=0`.
- Threshold: `predict_proba >= 0.5`.
- Unseen-condition validation: `GroupKFold(5)` by `condition`.
- Seen-condition reference: `StratifiedKFold(5)` over fault-family labels.
- Held-out test: `GroupShuffleSplit(test_size=0.3, random_state=0)`; 6,550 windows in `report.json`.
- Artifact `model.joblib` is fitted on all 22,500 windows after metrics are generated.

Synthetic unseen-CV pooled precision/recall/F1 is `0.9703 / 0.9746 / 0.9724`; fold F1 mean is `0.9718`. Held-out confusion is TN 1009, FP 341, FN 28, TP 5172.

### 6.2 Real pipeline

- Input: `nln_features.csv` when available, or `edgesense_ml/data/nln_real` merge output.
- `nln_features.csv` must include `FEATURE_NAMES + all ch* names + label/fault/severity/setup/speed/condition`.
- Baseline grouping: `(setup, speed)`.
- Healthy rows: `label == 0`.
- Baseline for every column:

$$median = Q_{50}(healthy)$$

$$IQR = Q_{75}(healthy)-Q_{25}(healthy)$$

- Scale-free set imported from `common_features.py` is `core_crest`, `core_kurtosis`, `core_skew`, `core_shape`, `core_impulse`, `core_band_0_200`, `core_band_200_500`, `core_band_500_1000`, `core_entropy`. It is stored in `model_real.joblib`. None of these names is currently part of the 96 real vector, so the 96 live names all receive median/IQR normalization when not scale-free and when a baseline entry contains the name.
- Cross-validation: `GroupKFold(5).split(X, y, g)`, where `g=d.condition`.
- OOF probability is produced for every window by a fold that does not contain its condition.
- Fixed threshold: 0.5.
- 90%-recall threshold: 10th percentile of fault probabilities, equivalent to the threshold at which at least 90% of fault windows are retained under the computed empirical distribution.
- Final artifact: one Random Forest fitted on all 27,552 windows.

### 6.3 `report_real.json` exact metrics

- Windows: 27,552.
- Conditions: 114.
- Features: 96.
- ROC AUC: `0.8712`.
- 0.5 threshold: precision `0.7687`, recall `0.9494`, F1 `0.8495`, healthy false alarm `0.5065`, balanced accuracy `0.7214`.
- 90%-recall threshold: `0.6375`, healthy false alarm `0.2980`.

Healthy false alarm by variant:

| Variant | False alarm |
|---|---:|
| healthy 1 | 0.9547 |
| healthy 2 | 0.1770 |
| healthy 3 | 0.2890 |
| healthy noise | 0.5500 |
| new motor | 0.8433 |

Fault recall:

| Fault family | Recall |
|---|---:|
| align angular | 0.7531 |
| align combination | 1.0000 |
| align parallel | 1.0000 |
| bearing bpfi | 1.0000 |
| bearing bpfo | 1.0000 |
| bearing bsf | 1.0000 |
| bearing contaminated | 1.0000 |
| bearing pump | 1.0000 |
| bent shaft | 1.0000 |
| broken rotor bar | 1.0000 |
| cavitation discharge | 1.0000 |
| cavitation suction | 1.0000 |
| coupling | 1.0000 |
| impeller | 0.9905 |
| loose foot motor | 0.9944 |
| loose foot pump | 0.9964 |
| soft foot | 0.9435 |
| stator short | 0.3589 |
| unbalance motor | 1.0000 |
| unbalance pump | 1.0000 |

## 7. Hybrid Edge-Cloud Decision Engine and Docker

### 7.1 Routing rules

1. `vib_peak >= 9.0 g`: route `LOCAL_EDGE` regardless of cloud latency.
2. Probe cloud health and receive no `200`/JSON/status-ok location: sentinel `9999.0`; route `LOCAL_EDGE`.
3. `cloud_latency_ms > 100.0 ms`: route `LOCAL_EDGE`.
4. Otherwise: route `AZURE_CLOUD`.
5. Azure POST fails or exceeds `0.8` seconds: set target `LOCAL_EDGE (FALLBACK)`, reason includes Azure request failure, POST to local within `1.0` second, and record routing target `LOCAL_EDGE_FALLBACK`.
6. Local Edge failure: record `processed_by=ERROR` and a fallback/local routing label. It does not fabricate a probability.

A CPU >80% rule is documented in `readme_md.md` and present as dashboard-known-limit text, but `decision_engine.py` reads only CPU and does not currently implement a CPU routing threshold. `psutil.cpu_percent(interval=None)` is still collected in `inspect_system()`.

Packet loss is not directly inspected. The cloud health probe's failure becomes unreachable/sentinel; the decision engine does not parse packet-loss statistics.

### 7.2 Lock and process control

- Lock: `data/.decision_engine.lock`.
- `_acquire_instance_lock()` opens the lock file, obtains `LOCK_EX|LOCK_NB`, writes PID, and flushes.
- A second engine instance gets `BlockingIOError`, prints “Another EdgeSense decision engine instance is already running,” and exits.
- On normal return/error, the lock is released and closed.
- The dashboard stream API probes the lock and a fallback PID file `data/.decision_engine.pid`.

### 7.3 CLI

```text
--source PATH     override CSV source
--interval FLOAT  seconds between rows, default 1.0
--limit INT       stop after N iterations; 0 means no iteration limit
--loop            restart at the first row forever
```

Behavior details:

- `--loop --limit 5` stops after five iterations even though loop mode is true.
- `--limit 0 --loop` runs forever.
- `--limit 0` without `--loop` processes the file once.
- Negative interval/limit is rejected by argparse.
- Effective sleep is `max(0, interval - elapsed_since_iteration_start)`.

### 7.4 Environment variables

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `CLOUD_URL` | engine/dashboard/docker | `http://20.204.11.46:8002/predict` | Azure `/predict` endpoint. |
| `LOCAL_EDGE_URL` | engine/dashboard/docker | `http://localhost:8001/predict` | Local `/predict` endpoint. |
| `SERVICE_LOCATION` | ML service | `LOCAL_EDGE` | Adds location to health and prediction responses. |
| `PORT` | ML service/Docker | `8001` | ML HTTP listen port. Use `8002` in Azure compose invocation. |
| `MODEL_PATH` | ML service | repository `model.joblib` | Overrides synthetic model artifact path. |
| `REAL_MODEL_PATH` | ML service | repository `model_real.joblib` | Overrides real model artifact path. |
| `EDGESENSE_DATA_SOURCE` | no dedicated live engine read found | unset | The source selection code currently uses `--source`/default CSV, not this variable. |
| `EDGESENSE_DECISION_CSV` | engine/dashboard | `data/decision_events.csv` | Overrides decision-event CSV path. |
| `EDGESENSE_EVENT_LOG` | engine/dashboard sync | unset | Optional JSON-lines event log. |
| `EDGESENSE_DB_PATH` | dashboard | `dashboard/data/edgesense.db` | Overrides SQLite database path. |
| `CLOUD_HEALTH_URL` | `start.sh` | derived from `CLOUD_URL` | Overrides derived Azure health URL. |

### 7.5 ML service API

#### `GET /`

Response fields:

```json
{
  "status": "ok",
  "location": "LOCAL_EDGE|AZURE_CLOUD",
  "model": "EdgeSense Random Forest",
  "default_model_mode": "real",
  "real_model_loaded": true
}
```

#### `POST /predict`

Pydantic request:

```json
{
  "features": {},
  "model_mode": "real",
  "features_normalized": false,
  "setup": null,
  "speed": null,
  "operating_point": null,
  "simulation": null
}
```

Validation:

- `model_mode` must be `real` or `synthetic`.
- Every active model feature name must exist.
- Every active feature must be finite; NaN/Inf is rejected.
- Missing/invalid data returns FastAPI 422.
- Real unnormalized input resolves setup/speed and baseline or falls back to `(Motor-2,100)`.
- Real normalized input uses the supplied 96 values unchanged.
- Synthetic input uses the 21 names unchanged.
- Random Forest class 1 probability is confidence.
- Threshold 0.5 produces the anomaly Boolean.
- The probability and inference time are rounded.

Success response:

```json
{
  "processed_by": "LOCAL_EDGE|AZURE_CLOUD",
  "model": "EdgeSense Random Forest (Real NLN-EMP 96f)",
  "model_version": "real_96f|synthetic_21f",
  "is_anomaly": true,
  "confidence": 0.9432,
  "inference_time_ms": 12.34
}
```

### 7.6 Docker Compose

`edgecloud/docker-compose.yml` builds from repository root with `edgecloud/Dockerfile`.

- service name: `edge-ml-service`
- container name: `edgesense_local_ml`
- command: `python ml_service.py`
- default environment location: `LOCAL_EDGE`
- default host/container port mapping: `8001:8001`
- limits: 0.50 CPU, 512 MB memory
- engine service: `edgesense-engine`, container name `edgesense_engine`, network mode `host`
- engine environment derives endpoints from compose variables.

For Azure:

```bash
sudo env SERVICE_LOCATION=AZURE_CLOUD PORT=8002 docker compose -f edgecloud/docker-compose.yml up -d --build edge-ml-service
```

Azure port 8002 must be exposed in the Docker mapping and permitted by the VM network security group.

## 8. Every Nook and Cranny of the Dashboard

### 8.1 Tab structure

The UI has four tabs:

1. **Live Diagnosis**
2. **Edge-Cloud Monitoring**
3. **Model Evaluation**
4. **System & Limits**

Tab state is stored in `localStorage.edgesense.dashboard.tab`; URL hash also chooses a panel. Arrow keys switch tabs.

### 8.2 Live Diagnosis

#### Edge-Cloud Live Status

Shows Local Edge service, Azure Cloud service, cloud connectivity, current processor, recent failures, and fallback active. It is refreshed by edge-cloud polling every 2 seconds.

#### 1. Synthetic vs Real Comparison

Controls:

- preset synthetic waveform;
- window index;
- motor setup: motor 2 or motor 4, with null intentionally available to test missing setup;
- 12-column CSV upload: time plus five accelerometer, three current, three voltage columns;
- Run Compare;
- Inspect Waveform & Spectrum.

Comparison cards show synthetic and real prediction confidence/anomaly state. The real model label is explicitly `REAL (in-sample for model_real)` and is optimistic.

The cross-source chart toggles core and all feature sets. The 96-versus-21 table and heatmap use `report_comparison.json`.

#### 2. Live Monitor

Uses `POST /api/replay` and Server-Sent Events:

- source preset or CSV upload;
- model synthetic, real, or both;
- motor setup;
- start/stop replay;
- one window per second except interval 0 means no inter-window sleep in server SSE code.

Real replay points are marked `in-sample, optimistic`; synthetic points are marked `SIMULATED`. Confidence uses a red danger band above 0.5.

#### 3. Why Flagged?

Calculates robust z-scores $(value-median)/IQR$ for synthetic or real model data. It highlights the top three absolute z-scores. Synthetic z-scores explain distance from simulated healthy baseline and are not the normalized model inputs; real z-scores are baseline-normalized model inputs.

#### 4. Waveform and Spectrum

- selects mean channels or individual ch1 through ch5;
- decimates 20,000 samples to 1,000 points with step 20;
- decimates PSD display to roughly 2 Hz bins;
- limits the spectrum display to 0-2000 Hz;
- plots 1x and 2x shaft markers;
- plots BPFO at 3.05x and BPFI at 4.95x with shaft setup if available;
- contains a warning that real bearing dimensions differ.

#### 5. Alerts and Event History

- persisted SQLite alerts and events;
- refresh button;
- routing and latency charts;
- alerts can be acknowledged;
- alert generation trigger: probability >=0.5 and dashboard health state amber/red;
- severity critical if vib_peak >=9.0 or health state red, otherwise warning.

### 8.3 Edge-Cloud Monitoring

Controls:

- start stream;
- stop stream;
- mode real/synthetic;
- source badge;
- engine running badge.

KPI groups:

- Local Edge, Azure Cloud, Cloud Connectivity, Current Processing, Recent Cloud Failures, Fallback Active;
- total predictions, edge/cloud/fallback counts;
- average cloud latency, edge/cloud inference, average/min/max roundtrip;
- 21 live pump feature mini-line-charts grouped as vibration/electrical/mechanical-bearing;
- confidence, route distribution, anomaly distribution, cloud latency, response time, inference time, activity, routing decisions;
- newest prediction feed, newest rows first, 50-row UI cap;
- acknowledgement controls for alerts.

Polling is every 2 seconds for health, summary, alerts, 60-row health metrics, 60-row events, and mode.

### 8.4 Model Evaluation

- Real NLN-EMP KPIs and 96-feature metrics.
- Archive layout facts and measurement overview filters.
- Synthetic KPIs and 21-feature metrics.
- Fault recall per family, toggling real and simulated.
- Healthy false alarms for real variants.
- Fixed threshold comparison 0.5 vs 0.6375.
- Robustness scenarios at 600 windows per scenario.
- Hum augmentation benefit/cost.
- Feature importance: real model importances from fitted `model_real.joblib`; synthetic importances from `report.json`.
- 40 synthetic held-out samples with condition, true label, prediction, outcome, and probability; search/filter/sort controls.

### 8.5 System & Limits

- Implemented routing rules and interactive vib/latency/POST-failure sliders.
- Docker container limits.
- Laptop-only timing figures: not edge-device measurements.
- Decision-event JSON schema and examples.
- Known-limits accordion of 11 project limitations.

### 8.6 Dashboard backend routes

| Route | Method | State/files and behavior |
|---|---|---|
| `/` | GET | Redirect `/dashboard/`. |
| `/dashboard` | GET | Redirect `/dashboard/`. |
| `/dashboard/` | GET | Serve `dashboard/index.html`. |
| `/dashboard/{asset_name}` | GET | Serve only `app.js`, `tabs.js`, or `style.css`. |
| `/api/results` | GET | Read reports/CSV/Markdown/overview and load artifact/health state; return dashboard evaluation payload. |
| `/api/source/{filename}` | GET | Whitelisted plain-text source/report files only. |
| `/api/predict` | POST | Extract 21 or 96 features from raw arrays and record an SQLite event. |
| `/api/compare` | POST | Run synthetic and real models on the same supplied window. |
| `/api/preset/compare` | POST | Run both models on an indexed synthetic preset window. |
| `/api/upload/compare` | POST | Parse 12-column CSV and run both models on an indexed 1-second window. |
| `/api/spectrum` | POST | Build waveform/PSD payload from raw arrays. |
| `/api/preset/spectrum` | POST | Build spectrum from preset. |
| `/api/upload/spectrum` | POST | Parse uploaded CSV and build spectrum. |
| `/api/replay` | POST | Return SSE events for preset or uploaded replay. |
| `/api/history` | GET | Sync optional engine JSON log, then read newest SQLite events and summary. |
| `/api/alerts` | GET | Sync engine log and return newest alerts plus health state. |
| `/api/alerts/{alert_id}/ack` | POST | Mark an SQLite alert acknowledged. |
| `/api/edgecloud/events` | GET | Parse newest rows from decision-events CSV. |
| `/api/edgecloud/health-metrics` | GET | Build latest 21-feature rolling series from decision-events CSV. |
| `/api/edgecloud/summary` | GET | Aggregate routing, anomalies, timing, fallback, and latest deviation statistics. |
| `/api/edgecloud/health` | GET | Probe local/cloud health endpoints and lock/PID engine state. |
| `/api/edgecloud/mode` | GET | Read `data/stream_config.json`; defaults to real. |
| `/api/edgecloud/mode` | POST | Validate/replace stream mode in `data/stream_config.json`. |
| `/api/edgecloud/stream/status` | GET | Report engine lock/PID running state. |
| `/api/edgecloud/stream/start` | POST | Spawn `decision_engine.py --loop --interval ...` and write PID. |
| `/api/edgecloud/stream/stop` | POST | Send `SIGTERM` to engine PID and remove PID file. |

The dashboard has no `/api/health`, `/api/evaluation`, or `/api/edgecloud/config` route in `dashboard/server.py`. Equivalent data is exposed through `/api/results`, `/api/edgecloud/health`, `/api/edgecloud/summary`, `/api/edgecloud/mode`, and report/source routes.

### 8.7 SQLite and event import

SQLite tables:

- `events`: timestamp, source, model, JSON features, probability, anomaly, optional ground truth, routing, cloud latency, inference, and total roundtrip.
- `alerts`: timestamp, severity, probability, event ID, acknowledgement state, acknowledgement time.

If `EDGESENSE_EVENT_LOG` is set, dashboard sync inserts engine JSONL lines into SQLite once per timestamp/routing pair.

### 8.8 CSV event schema

`decision_events.csv` fields are exactly:

```text
timestamp
vib_rms
vib_peak
vib_crest
vib_kurtosis
vib_skew
vib_band_low
vib_band_high
vib_centroid
vib_entropy
vib_dom_freq
cur_rms
cur_unbalance
cur_thd
cur_sideband_ratio
volt_unbalance
shaft_hz
vib_h1
vib_h2
vib_h3
vib_bpfo_band
vib_bpfi_band
is_anomaly
confidence
ground_truth
processed_by
routing_target
routing_reason
cloud_latency_ms
inference_time_ms
total_roundtrip_ms
data_source
model_version
```

The live CSV is directly append-only and is also consumed by dashboard health/summary APIs with shared file locks.

## 9. Live Demo and Viva Defense Guide

### 9.1 Exact startup sequence

#### Terminal 1: local edge

```bash
cd ~/EdgeSense
sudo systemctl start docker
docker compose -f edgecloud/docker-compose.yml up -d --build edge-ml-service
docker ps
curl -fsS http://localhost:8001/
```

Build feature JSON from `model_real.joblib` and test real inference:

```bash
FEATURES=$(docker exec edgesense_local_ml python -c 'import json,joblib; print(json.dumps({name:0.0 for name in joblib.load("/app/model_real.joblib")["features"]}))')
curl -fsS -X POST http://localhost:8001/predict \
  -H 'Content-Type: application/json' \
  -d "{\"features\":${FEATURES},\"model_mode\":\"real\"}"
```

#### Terminal 2: Azure cloud

```bash
cd ~/EdgeSense
scp -i edgecloud/cloudkey.pem edgecloud/ml_service.py edgecloud/decision_engine.py edgecloud/Dockerfile edgecloud/docker-compose.yml edgecloud/requirements.txt cloudvm@20.204.11.46:~/EdgeSense/edgecloud/
scp -i edgecloud/cloudkey.pem edgesense_ml/model_real.joblib edgesense_ml/model.joblib edgesense_ml/simulated_features.csv cloudvm@20.204.11.46:~/EdgeSense/edgesense_ml/
ssh -i edgecloud/cloudkey.pem cloudvm@20.204.11.46
```

On the VM:

```bash
cd ~/EdgeSense
sudo docker rm -f cloud_ml_new
sudo env SERVICE_LOCATION=AZURE_CLOUD PORT=8002 docker compose -f edgecloud/docker-compose.yml up -d --build edge-ml-service
sudo docker ps
curl -fsS http://localhost:8002/
```

Expected location: `AZURE_CLOUD`.

#### Terminal 3: decision engine

```bash
cd ~/EdgeSense
CLOUD_URL=http://20.204.11.46:8002/predict \
LOCAL_EDGE_URL=http://localhost:8001/predict \
./venv/bin/python edgecloud/decision_engine.py --loop --interval 1
```

One-off run:

```bash
CLOUD_URL=http://20.204.11.46:8002/predict \
LOCAL_EDGE_URL=http://localhost:8001/predict \
./venv/bin/python edgecloud/decision_engine.py --limit 5
```

#### Terminal 4: dashboard

```bash
cd ~/EdgeSense
./venv/bin/python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000/dashboard/`.

### 9.2 Verify the full system

```bash
curl -fsS http://localhost:8001/
curl -fsS http://20.204.11.46:8002/
curl -fsS http://localhost:8000/api/edgecloud/health
curl -fsS http://localhost:8000/api/edgecloud/summary
```

A correct demo state is: local and Azure return status `ok`, location fields match, engine lock/PID is active, summary can read `data/decision_events.csv`, and the dashboard poll shows green or amber based on service reachability.

### 9.3 Network delay demonstration

Find the active interface:

```bash
ip -br link
```

For a wireless interface, for example `wlo1`:

```bash
sudo tc qdisc add dev wlo1 root netem delay 150ms
```

Remove it only if a rule exists:

```bash
sudo tc qdisc del dev wlo1 root
```

The script `edgecloud/test_network_degradation.sh` applies loopback latency, packet loss, and jitter interactively.

### 9.4 Crisp viva answers

**What does the project predict?**

It predicts whether a one-second pump window is normal or anomalous. The Random Forest is a binary normal/anomaly classifier and outputs an uncalibrated probability.

**Why 96 features?**

The real model needs 21 shared features plus five acceleration-channel sets of 15 vibration descriptors, totaling 96. This preserves sensor/channel information rather than averaging it all away.

**Why is the live demo hybrid?**

The live system replays clean bundled synthetic 21-feature rows but transforms them into the 96 real-model input and normalizes against real NLN-EMP baseline. This allows the real model to run without downloading 20.8 GB of the raw archive.

**Why is `model.joblib` not used as the default real deployment model?**

It was trained only on synthetic data and scores 0.50 balanced accuracy on real NLN-EMP test windows. The repository deliberately replaced it with `model_real.joblib` for real-mode and hybrid live inference.

**What is the 0.6375 threshold?**

It is an empirical real-model operating point that retains 90% fault recall while reducing healthy false alarm from 50.65% to 29.80% under the reported 0.6375 threshold. The live ML service still hardcodes 0.5 and does not change that threshold automatically.

**How does normalization prevent feature scale bias?**

For each operating point, healthy median and IQR are stored. A feature is transformed by `(value-median)/IQR`, so each operating point becomes relative to its commissioning healthy distribution. The live engine applies the same formula used during real training.

**How are train/test leakage prevented?**

Real training scores are generated with `GroupKFold(5)` grouped by condition. Synthetic training uses `GroupKFold(5)` by condition and an additional 30% condition-level held-out test. The final shipped models are refitted on all data after evaluation.

**Why are real metrics not as strong as synthetic metrics?**

Real healthy variants differ because the pump rig was reassembled, sensors and mounting vary, and classes and fault signatures are less separated. This produces high false alarms for some healthy sessions and lower recall for weak classes such as stator short and angular alignment.

**What is the edge/cloud decision rule?**

Emergency vibration routes local first. Otherwise, if cloud latency exceeds 100 ms or cloud cannot be reached, route local. If neither emergency nor degraded network is detected, Azure is primary. A failed Azure POST falls back to local.

**What does the 80% CPU rule mean?**

It is not currently implemented in `decision_engine.py`. The system only collects CPU and does not use it for routing. It is a known gap in the repository.

**What is the live engine lock?**

It is a nonblocking advisory `flock` on `data/.decision_engine.lock` that prevents two engine processes. The dashboard also uses a PID file fallback for stream status/stop.

**How does the dashboard detect health?**

It rewrites `/predict` to `/`, probes both endpoints with a 1.5-second request timeout, validates status `ok` and location, and combines that with recent CSV fallback state and engine PID/lock state.

**What is a false alarm?**

The fraction of genuinely healthy windows predicted as anomaly. It differs from precision and recall, and it is essential for pumps because `F1` may look high when faults dominate.

**What are the most important limitations?**

- Synthetic training does not transfer to real rigs.
- Real probabilities are uncalibrated.
- Real replay baselines/final model include the same windows in some in-sample context, so demonstration replay is optimistic.
- Healthy session variation is a major false-alarm issue.
- The synthetic dataset excludes 60 Hz OOD hum and other real variability; OOD hum false alarm reaches 86.17%.
- Real vibration/electrical recordings are randomly paired rather than synchronized.
- The 80% CPU rule is missing.
- Timings are not measured in the constrained 0.50 CPU/512 MB container.
- The dashboard health heuristic is not a validated alarm policy.

## Appendix A: Exact 96-feature order

The artifact's `features` list is:

```text
1  vib_rms
2  vib_peak
3  vib_crest
4  vib_kurtosis
5  vib_skew
6  vib_band_low
7  vib_band_high
8  vib_centroid
9  vib_entropy
10 vib_dom_freq
11 cur_rms
12 cur_unbalance
13 cur_thd
14 cur_sideband_ratio
15 volt_unbalance
16 shaft_hz
17 vib_h1
18 vib_h2
19 vib_h3
20 vib_bpfo_band
21 vib_bpfi_band
22 ch1_vib_rms
23 ch1_vib_peak
24 ch1_vib_crest
25 ch1_vib_kurtosis
26 ch1_vib_skew
27 ch1_vib_band_low
28 ch1_vib_band_high
29 ch1_vib_centroid
30 ch1_vib_entropy
31 ch1_vib_dom_freq
32 ch1_vib_h1
33 ch1_vib_h2
34 ch1_vib_h3
35 ch1_vib_bpfo_band
36 ch1_vib_bpfi_band
37 ch2_vib_rms
38 ch2_vib_peak
39 ch2_vib_crest
40 ch2_vib_kurtosis
41 ch2_vib_skew
42 ch2_vib_band_low
43 ch2_vib_band_high
44 ch2_vib_centroid
45 ch2_vib_entropy
46 ch2_vib_dom_freq
47 ch2_vib_h1
48 ch2_vib_h2
49 ch2_vib_h3
50 ch2_vib_bpfo_band
51 ch2_vib_bpfi_band
52 ch3_vib_rms
53 ch3_vib_peak
54 ch3_vib_crest
55 ch3_vib_kurtosis
56 ch3_vib_skew
57 ch3_vib_band_low
58 ch3_vib_band_high
59 ch3_vib_centroid
60 ch3_vib_entropy
61 ch3_vib_dom_freq
62 ch3_vib_h1
63 ch3_vib_h2
64 ch3_vib_h3
65 ch3_vib_bpfo_band
66 ch3_vib_bpfi_band
67 ch4_vib_rms
68 ch4_vib_peak
69 ch4_vib_crest
70 ch4_vib_kurtosis
71 ch4_vib_skew
72 ch4_vib_band_low
73 ch4_vib_band_high
74 ch4_vib_centroid
75 ch4_vib_entropy
76 ch4_vib_dom_freq
77 ch4_vib_h1
78 ch4_vib_h2
79 ch4_vib_h3
80 ch4_vib_bpfo_band
81 ch4_vib_bpfi_band
82 ch5_vib_rms
83 ch5_vib_peak
84 ch5_vib_crest
85 ch5_vib_kurtosis
86 ch5_vib_skew
87 ch5_vib_band_low
88 ch5_vib_band_high
89 ch5_vib_centroid
90 ch5_vib_entropy
91 ch5_vib_dom_freq
92 ch5_vib_h1
93 ch5_vib_h2
94 ch5_vib_h3
95 ch5_vib_bpfo_band
96 ch5_vib_bpfi_band
```
