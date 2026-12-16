"""FastAPI server for the EdgeSense hybrid edge-cloud dashboard.

Run from repository root:
    uvicorn dashboard.server:app --port 8000
Open:
    http://localhost:8000/dashboard/
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel
import requests

from dashboard import adapter

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = adapter.REPO_ROOT
ML_DIR = adapter.ML_DIR
CLOUD_DIR = adapter.CLOUD_DIR
DEFAULT_DB_PATH = DASHBOARD_DIR / "data" / "edgesense.db"

_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")

SAFE_SOURCE_WHITELIST: dict[str, Path] = {
    "report.json": ML_DIR / "report.json",
    "report_real.json": ML_DIR / "report_real.json",
    "report_comparison.json": ML_DIR / "report_comparison.json",
    "report_robustness.json": ML_DIR / "report_robustness.json",
    "report_no_hum_aug.json": ML_DIR / "report_no_hum_aug.json",
    "report_base15.json": ML_DIR / "report_base15.json",
    "comparison.md": ML_DIR / "comparison.md",
    "sample_predictions.csv": ML_DIR / "sample_predictions.csv",
    "nln_emp_measurement_overview.csv": ML_DIR / "nln_emp_measurement_overview.csv",
    "README.md": ML_DIR / "README.md",
    "README_REAL_DATA.md": ML_DIR / "README_REAL_DATA.md",
}


def _sanitize_text(text: str | None) -> str | None:
    if text is None:
        return None
    return _IP_RE.sub("<configured-host>", text)


def _db_path() -> Path:
    env_p = os.getenv("EDGESENSE_DB_PATH")
    return Path(env_p) if env_p else DEFAULT_DB_PATH


def _get_conn() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            model TEXT NOT NULL,
            features TEXT NOT NULL,
            probability REAL NOT NULL,
            anomaly INTEGER NOT NULL,
            ground_truth TEXT,
            routing TEXT,
            cloud_latency_ms REAL,
            inference_time_ms REAL,
            total_round_trip_time_ms REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            severity TEXT NOT NULL,
            probability REAL NOT NULL,
            event_id INTEGER,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            acknowledged_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def compute_health_state(conn: sqlite3.Connection) -> dict[str, Any]:
    """Compute green/amber/red banner from last 10 events using decision_engine threshold."""
    rows = conn.execute(
        "SELECT id, features, probability, anomaly FROM events ORDER BY id DESC LIMIT 10"
    ).fetchall()
    n_window = len(rows)
    n_flagged = 0
    max_vib_peak = 0.0
    emergency_triggered = False

    for r in rows:
        prob = float(r["probability"])
        if prob >= 0.5:
            n_flagged += 1
        try:
            feats = json.loads(r["features"])
            vp = float(feats.get("vib_peak", 0.0))
        except Exception:
            vp = 0.0
        if vp > max_vib_peak:
            max_vib_peak = vp
        if vp >= adapter.EMERGENCY_VIB_THRESHOLD:
            emergency_triggered = True

    if emergency_triggered or n_flagged >= 3:
        state = "red"
        reason = (
            f"vib_peak >= {adapter.EMERGENCY_VIB_THRESHOLD} g in last {n_window} windows"
            if emergency_triggered
            else f"{n_flagged} of last {n_window} windows have confidence >= 0.5"
        )
    elif n_flagged >= 1:
        state = "amber"
        reason = f"{n_flagged} of last {n_window} windows have confidence >= 0.5"
    else:
        state = "green"
        reason = f"0 of last {n_window} windows flagged; max vib_peak {max_vib_peak:.2f} g"

    return {
        "state": state,
        "reason": reason,
        "label": "dashboard heuristic, not a validated alarm policy",
        "emergency_vib_threshold": adapter.EMERGENCY_VIB_THRESHOLD,
        "n_window": n_window,
        "n_flagged": n_flagged,
        "max_vib_peak": round(max_vib_peak, 4),
    }


def _record_event_and_maybe_alert(
    conn: sqlite3.Connection,
    *,
    source: str,
    model_name: str,
    features: dict[str, float],
    probability: float,
    anomaly: bool,
    ground_truth: dict[str, Any] | None = None,
    routing: str | None = None,
    cloud_latency_ms: float | None = None,
    inference_time_ms: float | None = None,
    total_round_trip_time_ms: float | None = None,
) -> tuple[int, dict[str, Any], bool]:
    ts = _utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO events (
            timestamp, source, model, features, probability, anomaly,
            ground_truth, routing, cloud_latency_ms, inference_time_ms, total_round_trip_time_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            source,
            model_name,
            json.dumps(features),
            float(probability),
            1 if anomaly else 0,
            json.dumps(ground_truth) if (model_name == "synthetic" and ground_truth is not None) else None,
            routing,
            cloud_latency_ms,
            inference_time_ms,
            total_round_trip_time_ms,
        ),
    )
    event_id = int(cur.lastrowid)
    conn.commit()

    health = compute_health_state(conn)
    alert_created = False
    vib_peak = float(features.get("vib_peak", 0.0))
    if probability >= 0.5 and health["state"] in ("red", "amber"):
        severity = (
            "critical"
            if (vib_peak >= adapter.EMERGENCY_VIB_THRESHOLD or health["state"] == "red")
            else "warning"
        )
        conn.execute(
            """
            INSERT INTO alerts (timestamp, severity, probability, event_id, acknowledged, acknowledged_at)
            VALUES (?, ?, ?, ?, 0, NULL)
            """,
            (ts, severity, float(probability), event_id),
        )
        conn.commit()
        alert_created = True

    return event_id, health, alert_created


def sync_engine_event_log(conn: sqlite3.Connection) -> int:
    """Import JSON lines from EDGESENSE_EVENT_LOG (if set) into events with source='engine'."""
    log_env = os.getenv("EDGESENSE_EVENT_LOG")
    if not log_env:
        return 0
    log_path = Path(log_env)
    if not log_path.is_file():
        return 0

    inserted = 0
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        ts = str(ev.get("timestamp") or "")
        routing = ev.get("routing_decision") or ev.get("processing_location") or "UNKNOWN"
        if not ts:
            continue
        exists = conn.execute(
            "SELECT 1 FROM events WHERE source = 'engine' AND timestamp = ? AND routing = ? LIMIT 1",
            (ts, routing),
        ).fetchone()
        if exists:
            continue

        feats = ev.get("features") if isinstance(ev.get("features"), dict) else {}
        prob = float(ev.get("anomaly_probability") or 0.0)
        anom = 1 if ev.get("anomaly_detected") else 0
        data_source = ev.get("data_source")
        gt = ev.get("ground_truth") if data_source in {"synthetic", "real_model_sim_stream"} else None
        model_name = "real" if data_source in {"real", "real_model_sim_stream"} else "synthetic"
        cur = conn.execute(
            """
            INSERT INTO events (
                timestamp, source, model, features, probability, anomaly,
                ground_truth, routing, cloud_latency_ms, inference_time_ms, total_round_trip_time_ms
            ) VALUES (?, 'engine', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                model_name,
                json.dumps(feats),
                prob,
                anom,
                json.dumps(gt) if gt is not None else None,
                str(routing),
                ev.get("cloud_latency_ms"),
                ev.get("inference_time_ms"),
                ev.get("total_round_trip_time_ms"),
            ),
        )
        event_id = int(cur.lastrowid)
        inserted += 1
        conn.commit()
        health = compute_health_state(conn)
        vib_peak = float(feats.get("vib_peak", 0.0))
        if prob >= 0.5 and health["state"] in ("red", "amber"):
            sev = "critical" if (vib_peak >= adapter.EMERGENCY_VIB_THRESHOLD or health["state"] == "red") else "warning"
            conn.execute(
                """
                INSERT INTO alerts (timestamp, severity, probability, event_id, acknowledged, acknowledged_at)
                VALUES (?, ?, ?, ?, 0, NULL)
                """,
                (ts, sev, prob, event_id),
            )
            conn.commit()
    return inserted


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_text_safe(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def _read_csv_rows_safe(path: Path) -> list[dict[str, str]] | None:
    if not path.is_file():
        return None
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return None


def _read_nln_index_facts() -> dict[str, Any] | None:
    """Return archive layout facts only; NEVER expose the URL."""
    raw = _read_json_safe(ML_DIR / "nln_emp_index.json")
    if not raw:
        return None
    blocks = raw.get("blocks") or []
    files = [f[0] for b in blocks for f in (b.get("files") or []) if isinstance(f, list) and f]
    modalities = sorted({p.split("/")[0] for p in files if "/" in p})
    setups = sorted({p.split("/")[1] for p in files if len(p.split("/")) > 2})
    speeds = sorted({p.split("/")[2] for p in files if len(p.split("/")) > 3}, key=lambda s: int(s) if s.isdigit() else 0)
    return {
        "outer_pack_size_bytes": raw.get("outer_pack_size"),
        "n_blocks": len(blocks),
        "n_files": len(files),
        "modalities": modalities,
        "setups": setups,
        "speeds": speeds,
    }


def _read_docker_limits() -> dict[str, str]:
    dc = _read_text_safe(CLOUD_DIR / "docker-compose.yml") or ""
    cpus_m = re.search(r"cpus:\s*['\"]?([0-9.]+)['\"]?", dc)
    mem_m = re.search(r"memory:\s*['\"]?([0-9A-Za-z]+)['\"]?", dc)
    return {
        "cpus": cpus_m.group(1) if cpus_m else "0.50",
        "memory": mem_m.group(1) if mem_m else "512M",
    }


# ---------------------------------------------------------------------------
# FastAPI App & Pydantic Schemas
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    conn = _get_conn()
    conn.close()
    yield


app = FastAPI(title="EdgeSense Dashboard API", lifespan=lifespan)


class PredictRequest(BaseModel):
    model: Literal["synthetic", "real"]
    vib: list[list[float]]
    elec: list[list[float]]
    setup: str | None = None
    speed: str | None = None


class CompareRequest(BaseModel):
    vib: list[list[float]]
    elec: list[list[float]]
    setup: str | None = None
    speed: str | None = None


class SpectrumRequest(BaseModel):
    vib: list[list[float]]
    elec: list[list[float]]
    setup: str | None = None
    channel: int | None = None


class PresetSelectRequest(BaseModel):
    preset: str
    window_index: int = 0
    setup: str | None = None
    channel: int | None = None


@app.get("/")
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/dashboard/")


@app.get("/dashboard", include_in_schema=False)
def dashboard_redirect() -> RedirectResponse:
    return RedirectResponse(url="/dashboard/")


@app.get("/dashboard/", include_in_schema=False)
def dashboard_index() -> FileResponse:
    return FileResponse(DASHBOARD_DIR / "index.html", media_type="text/html")


@app.get("/dashboard/{asset_name}", include_in_schema=False)
def dashboard_asset(asset_name: str) -> FileResponse:
    """Serve only browser assets; never expose Python, tests, or runtime data files."""
    assets = {"app.js", "tabs.js", "style.css"}
    if asset_name not in assets:
        raise HTTPException(status_code=404, detail="Dashboard asset not found.")
    return FileResponse(DASHBOARD_DIR / asset_name)


@app.get("/api/results")
def get_results() -> dict[str, Any]:
    report_sim = _read_json_safe(ML_DIR / "report.json")
    report_real = _read_json_safe(ML_DIR / "report_real.json")

    real_feat_imp: dict[str, float] | None = None
    real_feat_imp_note = "not available"
    if adapter.ARTIFACTS.real_bundle is not None:
        m_real = adapter.ARTIFACTS.real_bundle["model"]
        cols_real = list(adapter.ARTIFACTS.real_bundle["features"])
        real_feat_imp = {
            c: round(float(v), 5)
            for c, v in sorted(zip(cols_real, m_real.feature_importances_), key=lambda kv: -kv[1])
        }
        real_feat_imp_note = "computed from model_real.joblib, fitted on all windows"

    conn = _get_conn()
    try:
        sync_engine_event_log(conn)
        health = compute_health_state(conn)
    finally:
        conn.close()

    return {
        "report": report_sim,
        "report_real": report_real,
        "report_comparison": _read_json_safe(ML_DIR / "report_comparison.json"),
        "report_robustness": _read_json_safe(ML_DIR / "report_robustness.json"),
        "report_no_hum_aug": _read_json_safe(ML_DIR / "report_no_hum_aug.json"),
        "report_base15": _read_json_safe(ML_DIR / "report_base15.json"),
        "comparison_md": _read_text_safe(ML_DIR / "comparison.md"),
        "sample_predictions": _read_csv_rows_safe(ML_DIR / "sample_predictions.csv"),
        "nln_overview": _read_csv_rows_safe(ML_DIR / "nln_emp_measurement_overview.csv"),
        "nln_index_facts": _read_nln_index_facts(),
        "status": {
            "model_sim_available": adapter.ARTIFACTS.sim_bundle is not None,
            "model_real_available": adapter.ARTIFACTS.real_bundle is not None,
            "model_real_error": adapter.ARTIFACTS.real_error,
            "sklearn_warnings": sorted(
                set(adapter.ARTIFACTS.sim_warnings + adapter.ARTIFACTS.real_warnings)
            ),
            "simulated_features_baseline_ready": adapter.ARTIFACTS.sim_healthy_baseline is not None,
            "available_baselines": adapter.ARTIFACTS.available_baselines(),
            "presets": [
                {"id": k, **{pk: pv for pk, pv in v.items() if pk != "mode"}}
                for k, v in adapter.SIMULATED_PRESETS.items()
            ],
            "routing_constants": {
                "emergency_vib_threshold": adapter.EMERGENCY_VIB_THRESHOLD,
                "max_latency_threshold_ms": adapter.MAX_LATENCY_THRESHOLD_MS,
                "probe_timeout_s": 0.5,
                "cloud_timeout_s": 0.8,
                "edge_timeout_s": 1.0,
                "sentinel_ms": 9999.0,
                "endpoints": "configured via CLOUD_URL / LOCAL_EDGE_URL",
            },
            "edge_container_limits": _read_docker_limits(),
            "health_state": health,
        },
        "model_details": {
            "synthetic": {
                "n_features": report_sim.get("n_features") if report_sim else 21,
                "feature_importance": report_sim.get("feature_importance") if report_sim else None,
                "confusion_matrix": (
                    report_sim.get("heldout_test", {}).get("confusion") if report_sim else None
                ),
            },
            "real": {
                "n_features": report_real.get("n_features") if report_real else 96,
                "feature_importance": real_feat_imp,
                "feature_importance_note": real_feat_imp_note,
                "confusion_matrix": "not reported",
            },
        },
    }


@app.get("/api/source/{filename}")
def get_whitelisted_source(filename: str) -> PlainTextResponse:
    path = SAFE_SOURCE_WHITELIST.get(filename)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Source file not found or not exposed.")
    return PlainTextResponse(path.read_text(encoding="utf-8"))


@app.post("/api/predict")
def post_predict(req: PredictRequest) -> JSONResponse:
    try:
        v, e = adapter.validate_signals(req.vib, req.elec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    vib_win = v[:, : adapter.WINDOW]
    elec_win = e[:, : adapter.WINDOW]

    if req.model == "synthetic":
        if adapter.ARTIFACTS.sim_bundle is None:
            raise HTTPException(status_code=503, detail="model not available")
        res = adapter.predict_synthetic(vib_win, elec_win)
        conn = _get_conn()
        try:
            event_id, health, alert_created = _record_event_and_maybe_alert(
                conn,
                source="dashboard",
                model_name="synthetic",
                features=res["features"],
                probability=res["confidence"],
                anomaly=res["anomaly"],
                inference_time_ms=res["inference_time_ms"],
            )
        finally:
            conn.close()
        res["event_id"] = event_id
        res["health_state"] = health
        res["alert_created"] = alert_created
        res.setdefault("model", "synthetic_21_feature")
        return JSONResponse(res)

    # Real model
    if adapter.ARTIFACTS.real_bundle is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "model not available", "baseline_used": False},
        )
    try:
        res = adapter.predict_real(vib_win, elec_win, req.setup, speed_override=req.speed)
    except (ValueError, KeyError) as exc:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "baseline_used": False},
        )

    conn = _get_conn()
    try:
        event_id, health, alert_created = _record_event_and_maybe_alert(
            conn,
            source="dashboard",
            model_name="real",
            features=res["features"],
            probability=res["confidence"],
            anomaly=res["anomaly"],
            inference_time_ms=res["inference_time_ms"],
        )
    finally:
        conn.close()
    res["event_id"] = event_id
    res["health_state"] = health
    res["alert_created"] = alert_created
    return JSONResponse(res)


def _run_compare_pair(
    vib_win: Any,
    elec_win: Any,
    setup: str | None,
    speed: str | None = None,
) -> dict[str, Any]:
    if adapter.ARTIFACTS.sim_bundle is None:
        raise HTTPException(status_code=503, detail="synthetic model not available")

    # Validate setup strictly before running real model
    try:
        setup_key = adapter.normalize_setup(setup)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "baseline_used": False},
        )

    syn_res = adapter.predict_synthetic(vib_win, elec_win)

    real_res: dict[str, Any]
    if adapter.ARTIFACTS.real_bundle is None:
        real_res = {
            "model": "real",
            "available": False,
            "error": "model not available",
            "baseline_used": False,
            "data_tag": "REAL (in-sample for model_real)",
        }
        agree = None
    else:
        try:
            real_res = adapter.predict_real(vib_win, elec_win, setup_key, speed_override=speed)
            agree = bool(syn_res["anomaly"] == real_res["anomaly"])
        except (ValueError, KeyError) as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": str(exc), "baseline_used": False},
            )

    conn = _get_conn()
    try:
        syn_eid, health, syn_alert = _record_event_and_maybe_alert(
            conn,
            source="dashboard",
            model_name="synthetic",
            features=syn_res["features"],
            probability=syn_res["confidence"],
            anomaly=syn_res["anomaly"],
            inference_time_ms=syn_res["inference_time_ms"],
        )
        syn_res["event_id"] = syn_eid
        syn_res["alert_created"] = syn_alert

        if real_res.get("baseline_used"):
            real_eid, health, real_alert = _record_event_and_maybe_alert(
                conn,
                source="dashboard",
                model_name="real",
                features=real_res["features"],
                probability=real_res["confidence"],
                anomaly=real_res["anomaly"],
                inference_time_ms=real_res["inference_time_ms"],
            )
            real_res["event_id"] = real_eid
            real_res["alert_created"] = real_alert
    finally:
        conn.close()

    return {
        "synthetic": syn_res,
        "real": real_res,
        "agree": agree,
        "health_state": health,
    }


@app.post("/api/compare")
def post_compare(req: CompareRequest) -> Any:
    try:
        v, e = adapter.validate_signals(req.vib, req.elec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return _run_compare_pair(v[:, : adapter.WINDOW], e[:, : adapter.WINDOW], req.setup, req.speed)


@app.post("/api/preset/compare")
def post_preset_compare(req: PresetSelectRequest) -> Any:
    try:
        vib_list, elec_list, default_setup = adapter.generate_preset_windows(req.preset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    idx = max(0, min(req.window_index, len(vib_list) - 1))
    setup = req.setup if req.setup is not None else default_setup
    out = _run_compare_pair(vib_list[idx], elec_list[idx], setup)
    if isinstance(out, JSONResponse):
        return out
    out["preset"] = req.preset
    out["window_index"] = idx
    out["total_windows"] = len(vib_list)
    return out


@app.post("/api/upload/compare")
async def post_upload_compare(
    file: UploadFile = File(...),
    setup: str | None = Form(None),
    window_index: int = Form(0),
) -> Any:
    raw = (await file.read()).decode("utf-8", errors="replace")
    try:
        vib_list, elec_list = adapter.parse_uploaded_csv_windows(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    idx = max(0, min(window_index, len(vib_list) - 1))
    out = _run_compare_pair(vib_list[idx], elec_list[idx], setup)
    if isinstance(out, JSONResponse):
        return out
    out["window_index"] = idx
    out["total_windows"] = len(vib_list)
    return out


@app.post("/api/spectrum")
def post_spectrum(req: SpectrumRequest) -> dict[str, Any]:
    try:
        v, e = adapter.validate_signals(req.vib, req.elec)
        return adapter.compute_spectrum_payload(
            v[:, : adapter.WINDOW], e[:, : adapter.WINDOW], setup=req.setup, channel=req.channel
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/preset/spectrum")
def post_preset_spectrum(req: PresetSelectRequest) -> dict[str, Any]:
    try:
        vib_list, elec_list, default_setup = adapter.generate_preset_windows(req.preset)
        idx = max(0, min(req.window_index, len(vib_list) - 1))
        setup = req.setup if req.setup is not None else default_setup
        return adapter.compute_spectrum_payload(
            vib_list[idx], elec_list[idx], setup=setup, channel=req.channel
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/upload/spectrum")
async def post_upload_spectrum(
    file: UploadFile = File(...),
    setup: str | None = Form(None),
    window_index: int = Form(0),
    channel: int | None = Form(None),
) -> dict[str, Any]:
    raw = (await file.read()).decode("utf-8", errors="replace")
    try:
        vib_list, elec_list = adapter.parse_uploaded_csv_windows(raw)
        idx = max(0, min(window_index, len(vib_list) - 1))
        return adapter.compute_spectrum_payload(
            vib_list[idx], elec_list[idx], setup=setup, channel=channel
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/replay")
async def post_replay(request: Request) -> StreamingResponse:
    content_type = request.headers.get("content-type", "")
    preset_id: str | None = None
    model_choice: str = "synthetic"
    setup: str | None = None
    interval_sec: float = 1.0
    csv_text: str | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        model_choice = str(form.get("model") or "synthetic")
        setup = str(form.get("setup")) if form.get("setup") else None
        preset_id = str(form.get("preset")) if form.get("preset") else None
        try:
            interval_sec = max(0.0, float(form.get("interval_sec") or 1.0))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid interval_sec") from exc
        up = form.get("file")
        if up is not None and hasattr(up, "read"):
            csv_text = (await up.read()).decode("utf-8", errors="replace")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Invalid JSON request body") from exc
        preset_id = body.get("preset")
        model_choice = body.get("model") or "synthetic"
        setup = body.get("setup")
        try:
            interval_sec = max(0.0, float(body.get("interval_sec", 1.0)))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Invalid interval_sec") from exc

    if model_choice not in ("synthetic", "real", "both"):
        raise HTTPException(status_code=422, detail="model must be 'synthetic', 'real', or 'both'")

    if csv_text is not None:
        try:
            vib_list, elec_list = adapter.parse_uploaded_csv_windows(csv_text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        source_tag = "uploaded_csv"
    elif preset_id:
        try:
            vib_list, elec_list, default_setup = adapter.generate_preset_windows(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if setup is None:
            setup = default_setup
        source_tag = f"SIMULATED preset ({preset_id})"
    else:
        raise HTTPException(status_code=422, detail="Provide either a preset or a CSV upload.")

    if model_choice in ("real", "both"):
        if adapter.ARTIFACTS.real_bundle is None:
            raise HTTPException(status_code=503, detail="model not available")
        try:
            setup_key = adapter.normalize_setup(setup)
            # Pre-validate operating point on first window so invalid baseline errors return 422 before SSE starts
            adapter.predict_real(vib_list[0], elec_list[0], setup_key)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def event_stream():
        total = len(vib_list)
        for idx, (vw, ew) in enumerate(zip(vib_list, elec_list)):
            models_to_run = ["synthetic", "real"] if model_choice == "both" else [model_choice]
            for m_name in models_to_run:
                if m_name == "synthetic":
                    pred = adapter.predict_synthetic(vw, ew)
                    in_sample = False
                else:
                    pred = adapter.predict_real(vw, ew, setup)
                    in_sample = True

                conn = _get_conn()
                try:
                    eid, health, alert_created = _record_event_and_maybe_alert(
                        conn,
                        source="dashboard",
                        model_name=m_name,
                        features=pred["features"],
                        probability=pred["confidence"],
                        anomaly=pred["anomaly"],
                        inference_time_ms=pred["inference_time_ms"],
                    )
                finally:
                    conn.close()

                payload = {
                    "window_index": idx,
                    "total_windows": total,
                    "replay_source": source_tag,
                    "model": m_name,
                    "data_tag": pred["data_tag"],
                    "in_sample": in_sample,
                    "in_sample_label": "in-sample, optimistic" if in_sample else "SIMULATED",
                    "anomaly": pred["anomaly"],
                    "confidence": pred["confidence"],
                    "vib_peak": round(float(pred["features"].get("vib_peak", 0.0)), 4),
                    "shaft_hz": pred["shaft_hz"],
                    "baseline_used": pred["baseline_used"],
                    "event_id": eid,
                    "health_state": health,
                    "alert_created": alert_created,
                }
                yield f"data: {json.dumps(payload)}\n\n"
            if idx < total - 1 and interval_sec > 0:
                await asyncio.sleep(interval_sec)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/history")
def get_history(limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
    conn = _get_conn()
    try:
        imported = sync_engine_event_log(conn)
        rows = conn.execute(
            """
            SELECT id, timestamp, source, model, features, probability, anomaly,
                   ground_truth, routing, cloud_latency_ms, inference_time_ms, total_round_trip_time_ms
            FROM events ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()

        events = []
        routing_counts: dict[str, int] = {}
        inf_times: list[float] = []
        rtt_times: list[float] = []
        for r in rows:
            feats = {}
            try:
                feats = json.loads(r["features"])
            except Exception:
                pass
            gt = None
            if r["ground_truth"]:
                try:
                    gt = json.loads(r["ground_truth"])
                except Exception:
                    gt = None
            routing = r["routing"] or "DASHBOARD_LOCAL"
            routing_counts[routing] = routing_counts.get(routing, 0) + 1
            if r["inference_time_ms"] is not None:
                inf_times.append(float(r["inference_time_ms"]))
            if r["total_round_trip_time_ms"] is not None:
                rtt_times.append(float(r["total_round_trip_time_ms"]))

            events.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "source": r["source"],
                    "model": r["model"],
                    "data_tag": "SIMULATED" if r["model"] == "synthetic" else "REAL (in-sample for model_real)",
                    "vib_peak": round(float(feats.get("vib_peak", 0.0)), 4) if "vib_peak" in feats else None,
                    "probability": round(float(r["probability"]), 4),
                    "anomaly": bool(r["anomaly"]),
                    "ground_truth": gt,
                    "routing": _sanitize_text(r["routing"]),
                    "cloud_latency_ms": r["cloud_latency_ms"],
                    "inference_time_ms": r["inference_time_ms"],
                    "total_round_trip_time_ms": r["total_round_trip_time_ms"],
                }
            )

        health = compute_health_state(conn)
    finally:
        conn.close()

    return {
        "imported_engine_events": imported,
        "events": events,
        "summary": {
            "count": len(events),
            "routing_counts": routing_counts,
            "mean_inference_ms": round(sum(inf_times) / len(inf_times), 2) if inf_times else None,
            "mean_rtt_ms": round(sum(rtt_times) / len(rtt_times), 2) if rtt_times else None,
        },
        "health_state": health,
    }


@app.get("/api/alerts")
def get_alerts() -> dict[str, Any]:
    conn = _get_conn()
    try:
        sync_engine_event_log(conn)
        rows = conn.execute(
            """
            SELECT a.id, a.timestamp, a.severity, a.probability, a.event_id,
                   a.acknowledged, a.acknowledged_at, e.model, e.source
            FROM alerts a
            LEFT JOIN events e ON e.id = a.event_id
            ORDER BY a.id DESC LIMIT 200
            """
        ).fetchall()
        alerts = [
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "severity": r["severity"],
                "probability": round(float(r["probability"]), 4),
                "event_id": r["event_id"],
                "model": r["model"],
                "source": r["source"],
                "acknowledged": bool(r["acknowledged"]),
                "acknowledged_at": r["acknowledged_at"],
            }
            for r in rows
        ]
        health = compute_health_state(conn)
    finally:
        conn.close()
    return {"alerts": alerts, "health_state": health}


@app.post("/api/alerts/{alert_id}/ack")
def ack_alert(alert_id: int) -> dict[str, Any]:
    conn = _get_conn()
    try:
        row = conn.execute("SELECT id FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        ts = _utc_now_iso()
        conn.execute(
            "UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE id = ?",
            (ts, alert_id),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT id, timestamp, severity, probability, event_id, acknowledged, acknowledged_at FROM alerts WHERE id = ?",
            (alert_id,),
        ).fetchone()
    finally:
        conn.close()
    return {
        "id": updated["id"],
        "timestamp": updated["timestamp"],
        "severity": updated["severity"],
        "probability": round(float(updated["probability"]), 4),
        "event_id": updated["event_id"],
        "acknowledged": bool(updated["acknowledged"]),
        "acknowledged_at": updated["acknowledged_at"],
    }


# ---------------------------------------------------------------------------
# Edge-Cloud Monitoring (reads data/decision_events.csv & controls engine)
# ---------------------------------------------------------------------------

def _decision_csv_path() -> Path:
    env_path = os.getenv("EDGESENSE_DECISION_CSV")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "decision_events.csv"


def _decision_lock_path() -> Path:
    return _decision_csv_path().parent / ".decision_engine.lock"


def _decision_pid_path() -> Path:
    return _decision_csv_path().parent / ".decision_engine.pid"


def _local_edge_url() -> str:
    return os.getenv("LOCAL_EDGE_URL", "http://localhost:8001/predict")


def _cloud_url() -> str:
    return os.getenv("CLOUD_URL", "http://20.204.11.46:8002/predict")


def _safe_float(val: Any) -> float | None:
    import math

    if val is None or val == "":
        return None
    try:
        num = float(val)
        if not math.isfinite(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


HEALTH_METRIC_SPECS: dict[str, dict[str, str]] = {
    "vib_rms": {"label": "Vibration RMS", "unit": "g", "category": "vibration"},
    "vib_peak": {"label": "Vibration Peak", "unit": "g", "category": "vibration"},
    "vib_crest": {"label": "Crest Factor", "unit": "ratio", "category": "vibration"},
    "vib_kurtosis": {"label": "Kurtosis", "unit": "dimensionless", "category": "vibration"},
    "vib_skew": {"label": "Skewness", "unit": "dimensionless", "category": "vibration"},
    "vib_band_low": {"label": "Low-Frequency Band", "unit": "normalized PSD", "category": "vibration"},
    "vib_band_high": {"label": "High-Frequency Band", "unit": "normalized PSD", "category": "vibration"},
    "vib_centroid": {"label": "Spectral Centroid", "unit": "Hz", "category": "vibration"},
    "vib_entropy": {"label": "Spectral Entropy", "unit": "normalized", "category": "vibration"},
    "vib_dom_freq": {"label": "Dominant Frequency", "unit": "Hz", "category": "vibration"},
    "cur_rms": {"label": "Current RMS", "unit": "A", "category": "electrical"},
    "cur_unbalance": {"label": "Current Unbalance", "unit": "%", "category": "electrical"},
    "cur_thd": {"label": "Current THD", "unit": "ratio", "category": "electrical"},
    "cur_sideband_ratio": {"label": "Current Sideband Ratio", "unit": "ratio", "category": "electrical"},
    "volt_unbalance": {"label": "Voltage Unbalance", "unit": "%", "category": "electrical"},
    "shaft_hz": {"label": "Shaft Frequency", "unit": "Hz", "category": "mechanical"},
    "vib_h1": {"label": "1x Shaft Harmonic", "unit": "normalized PSD", "category": "mechanical"},
    "vib_h2": {"label": "2x Shaft Harmonic", "unit": "normalized PSD", "category": "mechanical"},
    "vib_h3": {"label": "3x Shaft Harmonic", "unit": "normalized PSD", "category": "mechanical"},
    "vib_bpfo_band": {"label": "BPFO Band", "unit": "normalized PSD", "category": "mechanical"},
    "vib_bpfi_band": {"label": "BPFI Band", "unit": "normalized PSD", "category": "mechanical"},
}


def _safe_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _read_decision_csv_rows(limit: int | None = None) -> list[dict[str, Any]]:
    import csv
    import fcntl
    from collections import deque

    csv_path = _decision_csv_path()
    if not csv_path.is_file():
        return []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            try:
                reader = csv.DictReader(fh)
                if limit is not None and limit > 0:
                    raw_rows = list(deque(reader, maxlen=limit))
                else:
                    raw_rows = list(reader)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        return []

    parsed: list[dict[str, Any]] = []
    for row in raw_rows:
        if not row or not row.get("timestamp"):
            continue
        cloud_lat = _safe_float(row.get("cloud_latency_ms"))
        if cloud_lat is not None and cloud_lat >= 9999.0:
            cloud_lat = None
        parsed.append({
            "timestamp": row.get("timestamp", ""),
            "is_anomaly": _safe_bool(row.get("is_anomaly")),
            "confidence": _safe_float(row.get("confidence")),
            "ground_truth": row.get("ground_truth", ""),
            "processed_by": row.get("processed_by", ""),
            "routing_target": row.get("routing_target", ""),
            "routing_reason": row.get("routing_reason", ""),
            "cloud_latency_ms": cloud_lat,
            "inference_time_ms": _safe_float(row.get("inference_time_ms")),
            "total_roundtrip_ms": _safe_float(row.get("total_roundtrip_ms")),
            "data_source": row.get("data_source", ""),
            "model_version": row.get("model_version", ""),
            "vib_peak": _safe_float(row.get("vib_peak")),
            "vib_rms": _safe_float(row.get("vib_rms")),
            "features": {
                k: _safe_float(row.get(k))
                for k in (
                    "vib_rms", "vib_peak", "vib_crest", "vib_kurtosis", "vib_skew",
                    "vib_band_low", "vib_band_high", "vib_centroid", "vib_entropy", "vib_dom_freq",
                    "cur_rms", "cur_unbalance", "cur_thd", "cur_sideband_ratio", "volt_unbalance",
                    "shaft_hz", "vib_h1", "vib_h2", "vib_h3", "vib_bpfo_band", "vib_bpfi_band",
                )
            },
        })
    return parsed


def _is_engine_running() -> tuple[bool, int | None]:
    import fcntl

    lock_path = _decision_lock_path()
    if lock_path.is_file():
        try:
            with lock_path.open("r", encoding="utf-8") as fh:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except BlockingIOError:
                    content = fh.read().strip()
                    pid = int(content) if content.isdigit() else None
                    return True, pid
        except Exception:
            pass

    pid_path = _decision_pid_path()
    if pid_path.is_file():
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            return True, pid
        except Exception:
            pass
    return False, None


@app.get("/api/edgecloud/events")
def get_edgecloud_events(limit: int = Query(100, ge=1, le=2000)) -> dict[str, Any]:
    rows = _read_decision_csv_rows(limit=limit)
    return {
        "events": rows,
        "count": len(rows),
        "csv_path": str(_decision_csv_path()),
    }


@app.get("/api/edgecloud/health-metrics")
def get_edgecloud_health_metrics(limit: int = Query(60, ge=1, le=240)) -> dict[str, Any]:
    """Return rolling 21-feature pump measurements from decision-engine CSV events."""
    rows = _read_decision_csv_rows(limit=limit)
    series: dict[str, dict[str, Any]] = {}

    for feature_name, spec in HEALTH_METRIC_SPECS.items():
        values = []
        for row in rows:
            features = row.get("features")
            value = features.get(feature_name) if isinstance(features, dict) else None
            if row.get("timestamp") and value is not None:
                values.append({"timestamp": row["timestamp"], "value": value})
        series[feature_name] = {**spec, "values": values}

    return {
        "window_limit": limit,
        "count": len(rows),
        "metrics": series,
        "source": "data/decision_events.csv",
    }


@app.get("/api/edgecloud/summary")
def get_edgecloud_summary() -> dict[str, Any]:
    rows = _read_decision_csv_rows(limit=None)
    total = len(rows)
    edge_count = 0
    cloud_count = 0
    cloud_failures = 0
    fallback_count = 0
    anomaly_count = 0
    normal_count = 0

    cloud_latencies: list[float] = []
    edge_inferences: list[float] = []
    cloud_inferences: list[float] = []
    roundtrips: list[float] = []

    for r in rows:
        proc = (r.get("processed_by") or "").upper()
        target = (r.get("routing_target") or "").upper()
        reason = (r.get("routing_reason") or "").upper()

        if "AZURE" in proc or "CLOUD" in proc:
            cloud_count += 1
        elif "LOCAL" in proc or "EDGE" in proc:
            edge_count += 1

        if "FALLBACK" in target or "FALLBACK" in reason:
            fallback_count += 1
        if "FAILED" in reason or "UNREACHABLE" in reason:
            cloud_failures += 1

        if r.get("is_anomaly") is True:
            anomaly_count += 1
        elif r.get("is_anomaly") is False:
            normal_count += 1

        if r.get("cloud_latency_ms") is not None:
            cloud_latencies.append(r["cloud_latency_ms"])
        if r.get("inference_time_ms") is not None:
            if "AZURE" in proc or "CLOUD" in proc:
                cloud_inferences.append(r["inference_time_ms"])
            elif "LOCAL" in proc or "EDGE" in proc:
                edge_inferences.append(r["inference_time_ms"])
        if r.get("total_roundtrip_ms") is not None:
            roundtrips.append(r["total_roundtrip_ms"])

    def _avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    latest_ev = rows[-1] if rows else None
    latest_deviations: list[dict[str, Any]] = []
    baseline = getattr(adapter.ARTIFACTS, "sim_healthy_baseline", None)
    if latest_ev and baseline and isinstance(latest_ev.get("features"), dict):
        for feat, val in latest_ev["features"].items():
            if val is None or feat not in baseline:
                continue
            med, iqr = baseline[feat]
            med = float(med)
            iqr = float(iqr)
            if not iqr:
                iqr = 1.0
            z = round((val - med) / iqr, 3)
            latest_deviations.append({"feature": feat, "z_score": z, "value": val, "baseline_median": round(med, 4)})
        latest_deviations.sort(key=lambda d: abs(d["z_score"]), reverse=True)

    return {
        "total_predictions": total,
        "edge_count": edge_count,
        "cloud_count": cloud_count,
        "edge_pct": round((edge_count / total) * 100.0, 1) if total else 0.0,
        "cloud_pct": round((cloud_count / total) * 100.0, 1) if total else 0.0,
        "cloud_failures": cloud_failures,
        "fallback_count": fallback_count,
        "anomaly_count": anomaly_count,
        "normal_count": normal_count,
        "avg_cloud_latency_ms": _avg(cloud_latencies),
        "avg_edge_inference_ms": _avg(edge_inferences),
        "avg_cloud_inference_ms": _avg(cloud_inferences),
        "avg_total_roundtrip_ms": _avg(roundtrips),
        "min_total_roundtrip_ms": round(min(roundtrips), 2) if roundtrips else None,
        "max_total_roundtrip_ms": round(max(roundtrips), 2) if roundtrips else None,
        "latest_event": latest_ev,
        "latest_feature_deviations": latest_deviations,
    }


@app.get("/api/edgecloud/health")
def get_edgecloud_health() -> dict[str, Any]:
    def _probe(url: str, expected_location: str) -> tuple[bool, float | None, str | None]:
        health_url = url.rsplit("/predict", 1)[0].rstrip("/") + "/"
        try:
            t0 = time.perf_counter()
            res = requests.get(health_url, timeout=1.5)
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            if res.status_code != 200:
                return False, lat, f"HTTP {res.status_code} from {health_url}"
            try:
                body = res.json()
            except ValueError:
                return False, lat, f"Invalid health response from {health_url}"
            if not isinstance(body, dict) or body.get("status") != "ok":
                return False, lat, f"Service at {health_url} did not report status=ok"
            location = body.get("location")
            if location != expected_location:
                return False, lat, f"Expected {expected_location}, got {location or 'unknown'}"
            return True, lat, None
        except requests.RequestException as exc:
            return False, None, f"{type(exc).__name__}: {exc}"

    edge_url = _local_edge_url()
    cloud_url = _cloud_url()
    edge_ok, edge_lat, edge_error = _probe(edge_url, "LOCAL_EDGE")
    cloud_ok, cloud_lat, cloud_error = _probe(cloud_url, "AZURE_CLOUD")
    recent = _read_decision_csv_rows(limit=20)
    recent_failures = sum(
        1 for r in recent
        if "FAILED" in (r.get("routing_reason") or "").upper()
        or "FALLBACK" in (r.get("routing_target") or "").upper()
    )
    latest = recent[-1] if recent else None
    fallback_occurring = bool(
        latest and "FALLBACK" in (latest.get("routing_target") or "").upper()
    )
    running, pid = _is_engine_running()

    if not edge_ok and not cloud_ok:
        overall_status = "red"
        overall_reason = "Both Local Edge and Azure Cloud inference services are offline."
    elif not edge_ok:
        overall_status = "red"
        overall_reason = "Local Edge service is offline (safety fallback unavailable)."
    elif not cloud_ok or fallback_occurring:
        overall_status = "amber"
        overall_reason = "Local Edge online; Azure Cloud unreachable or fallback active."
    else:
        overall_status = "green"
        overall_reason = "Local Edge and Azure Cloud services are online."

    return {
        "overall_status": overall_status,
        "overall_reason": overall_reason,
        "local_edge_available": edge_ok,
        "local_edge_latency_ms": edge_lat,
        "local_edge_endpoint": edge_url,
        "local_edge_error": edge_error,
        "azure_cloud_available": cloud_ok,
        "azure_cloud_latency_ms": cloud_lat,
        "azure_cloud_endpoint": cloud_url,
        "azure_cloud_error": cloud_error,
        "cloud_connectivity": "connected" if cloud_ok else "unreachable",
        "current_processing_location": latest.get("processed_by") if latest else ("AZURE_CLOUD" if cloud_ok else ("LOCAL_EDGE" if edge_ok else "UNAVAILABLE")),
        "recent_cloud_failures": recent_failures,
        "fallback_occurring": fallback_occurring,
        "engine_running": running,
        "engine_pid": pid,
    }


def _stream_config_path() -> Path:
    return _decision_csv_path().parent / "stream_config.json"


def _read_stream_mode() -> str:
    cfg = _stream_config_path()
    try:
        if cfg.is_file():
            data = json.loads(cfg.read_text(encoding="utf-8"))
            mode = str(data.get("mode", "")).strip().lower()
            if mode in {"real", "synthetic"}:
                return mode
    except Exception:
        pass
    return "real"


class StreamModeRequest(BaseModel):
    mode: str


@app.get("/api/edgecloud/mode")
def get_edgecloud_mode() -> dict[str, str]:
    return {"mode": _read_stream_mode()}


@app.post("/api/edgecloud/mode")
def set_edgecloud_mode(body: StreamModeRequest) -> dict[str, str]:
    mode = (body.mode or "").strip().lower()
    if mode not in {"real", "synthetic"}:
        raise HTTPException(status_code=422, detail="mode must be 'real' or 'synthetic'")
    cfg = _stream_config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"mode": mode}, indent=2) + "\n", encoding="utf-8")
    return {"status": "ok", "mode": mode}


@app.get("/api/edgecloud/stream/status")
def get_stream_status() -> dict[str, Any]:
    running, pid = _is_engine_running()
    return {"running": running, "pid": pid}


@app.post("/api/edgecloud/stream/start")
def start_stream(interval: float = Query(1.0, ge=0.1, le=60.0)) -> dict[str, Any]:
    import subprocess
    import sys

    running, pid = _is_engine_running()
    if running:
        return {"status": "already_running", "running": True, "pid": pid}

    engine_script = Path(__file__).resolve().parent.parent / "edgecloud" / "decision_engine.py"
    if not engine_script.is_file():
        raise HTTPException(status_code=404, detail="decision_engine.py not found")

    _decision_csv_path().parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, str(engine_script), "--loop", "--interval", str(interval)],
        cwd=str(engine_script.parent.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _decision_pid_path().write_text(str(proc.pid), encoding="utf-8")
    return {"status": "started", "running": True, "pid": proc.pid}


@app.post("/api/edgecloud/stream/stop")
def stop_stream() -> dict[str, Any]:
    import signal

    running, pid = _is_engine_running()
    if not running or pid is None:
        return {"status": "not_running", "running": False, "pid": None}
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        _decision_pid_path().unlink(missing_ok=True)
    except Exception:
        pass
    return {"status": "stopped", "running": False, "pid": pid}


__all__ = ["app"]


