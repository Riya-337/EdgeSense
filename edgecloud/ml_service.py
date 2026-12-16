import math
import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

SERVICE_DIR = Path(__file__).resolve().parent
REPO_ML_DIR = SERVICE_DIR.parent / "edgesense_ml"


def _resolve_artifact(filename: str, env_var: str | None = None) -> Path:
    if env_var and os.environ.get(env_var):
        return Path(os.environ[env_var]).expanduser().resolve()
    packaged = SERVICE_DIR / filename
    if packaged.is_file():
        return packaged.resolve()
    return (REPO_ML_DIR / filename).resolve()


MODEL_PATH = _resolve_artifact("model.joblib", "MODEL_PATH")
REAL_MODEL_PATH = _resolve_artifact("model_real.joblib", "REAL_MODEL_PATH")
SERVICE_LOCATION = os.environ.get("SERVICE_LOCATION", "LOCAL_EDGE")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Synthetic model artifact not found at {MODEL_PATH}; set MODEL_PATH to a valid model.joblib file."
    )
if not REAL_MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Real model artifact not found at {REAL_MODEL_PATH}; set REAL_MODEL_PATH to a valid model_real.joblib file."
    )

sim_bundle = joblib.load(MODEL_PATH)
sim_model = sim_bundle["model"]
sim_feature_names = list(sim_bundle["features"])
if list(sim_model.feature_names_in_) != sim_feature_names:
    raise ValueError(f"Model feature metadata does not match artifact: {MODEL_PATH}")

real_bundle = joblib.load(REAL_MODEL_PATH)
real_model = real_bundle["model"]
real_feature_names = list(real_bundle["features"])
real_baseline: dict[tuple[str, str], dict[str, tuple[float, float]]] = real_bundle["baseline"]
real_scale_free: set[str] = set(real_bundle.get("scale_free", []))
if list(real_model.feature_names_in_) != real_feature_names:
    raise ValueError(f"Model feature metadata does not match artifact: {REAL_MODEL_PATH}")

DEFAULT_OPERATING_POINT = ("Motor-2", "100")
SETUP_MAP = {
    "motor 2": "Motor-2",
    "motor-2": "Motor-2",
    "motor 4": "Motor-4",
    "motor-4": "Motor-4",
}


def _resolve_operating_point(data: "PredictionRequest") -> tuple[str, str]:
    op = data.operating_point or {}
    sim = data.simulation or {}
    raw_setup = data.setup or op.get("setup") or op.get("motor_setup") or sim.get("setup")
    raw_speed = data.speed if data.speed is not None else op.get("speed", op.get("speed_pct", sim.get("speed")))
    setup_key = SETUP_MAP.get(str(raw_setup).strip().lower()) if raw_setup else None
    speed_str = str(raw_speed).strip() if raw_speed is not None else None
    if setup_key and speed_str and (setup_key, speed_str) in real_baseline:
        return (setup_key, speed_str)
    return DEFAULT_OPERATING_POINT


app = FastAPI(title="EdgeSense ML Service")


class PredictionRequest(BaseModel):
    features: dict[str, float]
    model_mode: str = "real"
    features_normalized: bool = False
    setup: str | None = None
    speed: str | int | None = None
    operating_point: dict[str, Any] | None = None
    simulation: dict[str, Any] | None = None


@app.get("/")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "location": SERVICE_LOCATION,
        "model": "EdgeSense Random Forest",
        "default_model_mode": "real",
        "real_model_loaded": True,
    }


@app.post("/predict")
def predict(data: PredictionRequest) -> dict[str, Any]:
    mode = (data.model_mode or "real").strip().lower()
    if mode not in {"real", "synthetic"}:
        raise HTTPException(status_code=422, detail=f"Invalid model_mode {data.model_mode!r}; expected 'real' or 'synthetic'")

    if mode == "real":
        active_model = real_model
        active_features = real_feature_names
        model_version = "real_96f"
        model_label = "EdgeSense Random Forest (Real NLN-EMP 96f)"
    else:
        active_model = sim_model
        active_features = sim_feature_names
        model_version = "synthetic_21f"
        model_label = "EdgeSense Random Forest"

    missing = [name for name in active_features if name not in data.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing model features: {', '.join(missing[:10])}")
    if any(not math.isfinite(data.features[name]) for name in active_features):
        raise HTTPException(status_code=422, detail="Model features must all be finite numbers")

    if mode == "real":
        if data.features_normalized:
            row = {name: float(data.features[name]) for name in active_features}
        else:
            op_key = _resolve_operating_point(data)
            op_base = real_baseline[op_key]
            row = {}
            for name in active_features:
                val = float(data.features[name])
                if name not in real_scale_free and name in op_base:
                    med, iqr = op_base[name]
                    denom = iqr if iqr > 0 else abs(med) + 1e-12
                    val = (val - med) / denom
                row[name] = val
    else:
        row = {name: float(data.features[name]) for name in active_features}

    sample = pd.DataFrame([row], columns=active_features)
    start_time = time.perf_counter()
    probabilities = active_model.predict_proba(sample)[0]
    inference_time_ms = (time.perf_counter() - start_time) * 1000
    anomaly_index = list(active_model.classes_).index(1)
    confidence = float(probabilities[anomaly_index])

    return {
        "processed_by": SERVICE_LOCATION,
        "model": model_label,
        "model_version": model_version,
        "is_anomaly": confidence >= 0.5,
        "confidence": round(confidence, 4),
        "inference_time_ms": round(inference_time_ms, 2),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8001")))
