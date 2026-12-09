# EdgeSense Interactive Dashboard

FastAPI backend (`dashboard/server.py`, `dashboard/adapter.py`) and static frontend (`dashboard/index.html`, `dashboard/app.js`, `dashboard/style.css`) for inspecting the EdgeSense anomaly detection models and hybrid edge-cloud routing system.

## Dependencies

Install the Python dependencies required by the dashboard and ML pipeline:

```bash
pip install fastapi uvicorn numpy pandas scipy scikit-learn joblib pydantic python-multipart pytest httpx
```

*(Note: `model.joblib` and `model_real.joblib` were saved with `scikit-learn 1.8.0`. Loading under another version such as `1.9.1` emits a scikit-learn `InconsistentVersionWarning`; the server catches and surfaces the warning in the UI/API.)*

## Run

Run from the repository root (`EdgeSense/`):

```bash
uvicorn dashboard.server:app --port 8000
```

Then open:

```text
http://localhost:8000/dashboard/
```

Do not open `dashboard/index.html` directly over `file://`; the frontend loads `/api/results` and interactive endpoints from the FastAPI server.

### Optional Decision Engine Event Logging Hook

To import live/replay events from `edgecloud/decision_engine.py` into the dashboard's SQLite `events` table (`source = "engine"`), set `EDGESENSE_EVENT_LOG` to a JSONL file path for both the engine and the dashboard server:

```bash
export EDGESENSE_EVENT_LOG=dashboard/data/engine_events.jsonl
```

SQLite persistence is created automatically at `dashboard/data/edgesense.db` on first run (`dashboard/data/` is listed in `.gitignore`).

## Run Tests

Run the dashboard smoke tests and existing `edgecloud` tests from the repository root:

```bash
pytest dashboard/test_server.py -v
python -m unittest discover -s edgecloud -p "test_*.py" -v
```

## Artifact Requirements & Size Notes

The backend loads the following server-side artifacts from `edgesense_ml/` (never copied into `dashboard/` and never returned directly by any API endpoint):

| Artifact | Size | Required for |
|---|---|---|
| `edgesense_ml/model.joblib` | 15.01 MB | Simulated 21-feature predictions (`/api/predict`, `/api/compare`, `/api/replay`) |
| `edgesense_ml/model_real.joblib` | 16.15 MB | Real NLN-EMP 96-feature predictions and healthy baseline normalisation (if absent, real-model panels show `"model not available"`) |
| `edgesense_ml/simulated_features.csv` | 9.64 MB | Server-side healthy baseline (`label == 0` median/IQR) for the `"Why flagged?"` synthetic z-score chart |
| `edgesense_ml/report*.json`, `comparison.md`, `sample_predictions.csv`, `nln_emp_measurement_overview.csv`, `nln_emp_index.json` | < 1 MB total | Evaluation charts, tables, and archive facts (`/api/results`) |

**Git size note:** `model.joblib` (15.01 MB), `model_real.joblib` (16.15 MB), and `simulated_features.csv` (9.64 MB) are already tracked in this repository (`~40.8 MB` combined), while `edgesense_ml/data/` (ignored by `edgesense_ml/.gitignore`) and `dashboard/data/` (ignored by `.gitignore`) are excluded from Git. Do not commit newly generated large model or feature tables without confirmation.
