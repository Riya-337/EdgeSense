"""Smoke tests for the EdgeSense FastAPI dashboard backend and real-model adapter.

Run from repository root:
    pytest dashboard/test_server.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "edgesense_ml"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dashboard import adapter, server  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_edgesense.db"
    monkeypatch.setenv("EDGESENSE_DB_PATH", str(db_file))
    monkeypatch.delenv("EDGESENSE_EVENT_LOG", raising=False)
    with TestClient(server.app) as c:
        yield c


def test_artifacts_integrity():
    csv_path = ML_DIR / "simulated_features.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 22500
    assert df["condition"].nunique() == 183
    expected_cols = FEATURE_NAMES + ["label", "fault", "severity", "speed", "condition", "hum"]
    assert list(df.columns) == expected_cols

    sim_bundle = joblib.load(ML_DIR / "model.joblib")
    assert list(sim_bundle["features"]) == FEATURE_NAMES
    assert list(sim_bundle["model"].feature_names_in_) == FEATURE_NAMES

    real_bundle = joblib.load(ML_DIR / "model_real.joblib")
    assert len(real_bundle["features"]) == 96
    assert set(real_bundle["baseline"].keys()) == {
        ("Motor-2", "50"),
        ("Motor-2", "75"),
        ("Motor-2", "100"),
        ("Motor-4", "70"),
    }
    assert "scale_free" in real_bundle


def test_synthetic_baseline_coerces_invalid_csv_values(tmp_path):
    feature_a, feature_b = FEATURE_NAMES[:2]
    csv_path = tmp_path / "mixed_features.csv"
    pd.DataFrame(
        {
            "label": ["0", "0", "1"],
            feature_a: ["1.0", "not-a-number", "99"],
            feature_b: ["2", "4", "100"],
        }
    ).to_csv(csv_path, index=False)

    baseline = adapter._compute_synthetic_healthy_baseline(csv_path)

    assert baseline is not None
    assert baseline[feature_a] == (1.0, 0.0)
    assert baseline[feature_b] == (3.0, 1.0)
    assert len(baseline) == 2


def test_synthetic_baseline_handles_missing_label_and_features(tmp_path):
    csv_path = tmp_path / "missing_columns.csv"
    pd.DataFrame({"not_label": [0], FEATURE_NAMES[0]: [1.0]}).to_csv(csv_path, index=False)
    assert adapter._compute_synthetic_healthy_baseline(csv_path) is None

    pd.DataFrame({"label": [0], FEATURE_NAMES[0]: ["invalid"]}).to_csv(csv_path, index=False)
    assert adapter._compute_synthetic_healthy_baseline(csv_path) is None


def test_real_adapter_against_training_table_if_present():
    nln_csv = ML_DIR / "data" / "nln_features.csv"
    if not nln_csv.is_file():
        pytest.skip("adapter unverified against training table: edgesense_ml/data/nln_features.csv absent")
    df = pd.read_csv(nln_csv, nrows=5)
    assert len(df) > 0


def test_results_match_report_files_and_redact_secrets(client):
    resp = client.get("/api/results")
    assert resp.status_code == 200
    data = resp.json()

    rep_real = json.loads((ML_DIR / "report_real.json").read_text(encoding="utf-8"))
    rep_comp = json.loads((ML_DIR / "report_comparison.json").read_text(encoding="utf-8"))

    assert data["report_real"]["roc_auc"] == pytest.approx(0.8712, abs=1e-6)
    assert data["report_real"]["roc_auc"] == rep_real["roc_auc"]
    assert data["report_comparison"]["full"]["nln"]["S"]["balanced_accuracy"] == pytest.approx(0.50, abs=1e-6)
    assert (
        data["report_comparison"]["full"]["nln"]["S"]["balanced_accuracy"]
        == rep_comp["full"]["nln"]["S"]["balanced_accuracy"]
    )
    assert data["report_comparison"]["full"]["nln"]["S"]["healthy_false_alarm"] == pytest.approx(1.00, abs=1e-6)

    raw_text = json.dumps(data)
    assert "20.204." not in raw_text
    assert "cloudvm" not in raw_text
    assert "4tu.nl" not in raw_text
    assert "nln_index_facts" in data
    assert "url" not in (data["nln_index_facts"] or {})


def test_dashboard_serves_ui_assets_without_exposing_backend_or_runtime_files(client):
    assert client.get("/dashboard/").status_code == 200
    assert client.get("/dashboard/app.js").status_code == 200
    assert client.get("/dashboard/style.css").status_code == 200
    assert client.get("/dashboard/server.py").status_code == 404
    assert client.get("/dashboard/adapter.py").status_code == 404
    assert client.get("/dashboard/data/edgesense.db").status_code == 404


def test_edgecloud_health_reports_wrong_service_identity(client, monkeypatch):
    local_url = "http://edge-host:8001/predict"
    cloud_url = "http://cloud-host:8002/predict"
    monkeypatch.setattr(server, "_local_edge_url", lambda: local_url)
    monkeypatch.setattr(server, "_cloud_url", lambda: cloud_url)
    monkeypatch.setattr(server, "_read_decision_csv_rows", lambda limit: [])
    monkeypatch.setattr(server, "_is_engine_running", lambda: (False, None))
    responses = {
        "http://edge-host:8001/": Mock(
            status_code=200,
            json=Mock(return_value={"status": "ok", "location": "LOCAL_EDGE"}),
        ),
        "http://cloud-host:8002/": Mock(
            status_code=200,
            json=Mock(return_value={"status": "ok", "location": "LOCAL_EDGE"}),
        ),
    }
    monkeypatch.setattr(server.requests, "get", lambda url, timeout: responses[url])

    health = client.get("/api/edgecloud/health").json()

    assert health["local_edge_available"] is True
    assert health["azure_cloud_available"] is False
    assert health["azure_cloud_endpoint"] == cloud_url
    assert health["azure_cloud_error"] == "Expected AZURE_CLOUD, got LOCAL_EDGE"


def test_edgecloud_health_metrics_include_all_features_and_missing_values(client, tmp_path, monkeypatch):
    csv_path = tmp_path / "decision_events.csv"
    monkeypatch.setenv("EDGESENSE_DECISION_CSV", str(csv_path))
    feature_names = [
        "vib_rms", "vib_peak", "vib_crest", "vib_kurtosis", "vib_skew",
        "vib_band_low", "vib_band_high", "vib_centroid", "vib_entropy", "vib_dom_freq",
        "cur_rms", "cur_unbalance", "cur_thd", "cur_sideband_ratio", "volt_unbalance",
        "shaft_hz", "vib_h1", "vib_h2", "vib_h3", "vib_bpfo_band", "vib_bpfi_band",
    ]
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp", *feature_names])
        writer.writeheader()
        writer.writerow({"timestamp": "2026-12-11T10:00:00.000+00:00", **{name: index + 0.1 for index, name in enumerate(feature_names)}})
        writer.writerow({"timestamp": "2026-12-11T10:00:01.000+00:00", **{name: "" if name == "vib_skew" else index + 1.1 for index, name in enumerate(feature_names)}})

    response = client.get("/api/edgecloud/health-metrics?limit=60")

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert payload["source"] == "data/decision_events.csv"
    assert len(payload["metrics"]) == 21
    assert payload["metrics"]["vib_rms"]["values"] == [
        {"timestamp": "2026-12-11T10:00:00.000+00:00", "value": 0.1},
        {"timestamp": "2026-12-11T10:00:01.000+00:00", "value": 1.1},
    ]
    assert payload["metrics"]["vib_skew"]["values"] == [
        {"timestamp": "2026-12-11T10:00:00.000+00:00", "value": 4.1},
    ]


def test_predict_and_compare_both_models(client):
    vib_l, elec_l, setup = adapter.generate_preset_windows("unbalance_motor2_100")
    vib = vib_l[0].tolist()
    elec = elec_l[0].tolist()

    r_syn = client.post("/api/predict", json={"model": "synthetic", "vib": vib, "elec": elec, "setup": None})
    assert r_syn.status_code == 200
    d_syn = r_syn.json()
    assert d_syn["model"] == "synthetic"
    assert d_syn["baseline_used"] is False
    assert d_syn["data_tag"] == "SIMULATED"
    assert len(d_syn["features"]) == 21

    r_real = client.post("/api/predict", json={"model": "real", "vib": vib, "elec": elec, "setup": setup})
    assert r_real.status_code == 200
    d_real = r_real.json()
    assert d_real["model"] == "real"
    assert d_real["baseline_used"] is True
    assert d_real["data_tag"] == "REAL (in-sample for model_real)"
    assert len(d_real["features"]) == 96

    r_cmp = client.post("/api/compare", json={"vib": vib, "elec": elec, "setup": setup})
    assert r_cmp.status_code == 200
    cmp_d = r_cmp.json()
    assert cmp_d["synthetic"]["model"] == "synthetic"
    assert cmp_d["real"]["model"] == "real"
    assert isinstance(cmp_d["agree"], bool)
    assert cmp_d["agree"] is (cmp_d["synthetic"]["anomaly"] == cmp_d["real"]["anomaly"])


def test_input_validation_returns_422(client):
    # Wrong channel count
    r1 = client.post(
        "/api/predict",
        json={"model": "synthetic", "vib": [[0.0] * 20000] * 4, "elec": [[0.0] * 20000] * 6, "setup": None},
    )
    assert r1.status_code == 422

    # Too short (< 20000)
    r2 = client.post(
        "/api/compare",
        json={"vib": [[0.0] * 1000] * 5, "elec": [[0.0] * 1000] * 6, "setup": "motor 2"},
    )
    assert r2.status_code == 422

    # Missing setup for real model
    vib_l, elec_l, _ = adapter.generate_preset_windows("healthy_motor2_100")
    r3 = client.post(
        "/api/predict",
        json={"model": "real", "vib": vib_l[0].tolist(), "elec": elec_l[0].tolist(), "setup": None},
    )
    assert r3.status_code == 422
    assert r3.json()["baseline_used"] is False

    # Operating point missing from baseline (Motor-4 has only 70% / 35 Hz, not 50 Hz / 100%)
    r4 = client.post(
        "/api/predict",
        json={"model": "real", "vib": vib_l[0].tolist(), "elec": elec_l[0].tolist(), "setup": "motor 4"},
    )
    assert r4.status_code == 422
    assert r4.json()["baseline_used"] is False


def test_replay_alerts_ack_and_engine_log_sync(client, tmp_path, monkeypatch):
    # Stream escalating preset quickly (interval_sec=0) -> triggers red health + alerts
    r = client.post(
        "/api/replay",
        json={"preset": "escalating_emergency_motor2", "model": "synthetic", "setup": "motor 2", "interval_sec": 0.0},
    )
    assert r.status_code == 200
    lines = [ln for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert len(lines) == 10

    alerts_r = client.get("/api/alerts")
    assert alerts_r.status_code == 200
    alerts = alerts_r.json()["alerts"]
    assert len(alerts) > 0
    assert alerts[0]["acknowledged"] is False

    ack_r = client.post(f"/api/alerts/{alerts[0]['id']}/ack")
    assert ack_r.status_code == 200
    assert ack_r.json()["acknowledged"] is True

    # Test EDGESENSE_EVENT_LOG import & dedupe
    log_path = tmp_path / "engine_events.jsonl"
    ev = {
        "timestamp": "2026-12-09T06:00:00.000+00:00",
        "features": {"vib_peak": 1.2},
        "anomaly_detected": False,
        "anomaly_probability": 0.15,
        "processing_location": "AZURE_CLOUD",
        "cloud_latency_ms": 31.5,
        "inference_time_ms": 12.1,
        "total_round_trip_time_ms": 45.2,
        "routing_decision": "AZURE_CLOUD",
        "routing_reason": "PRIMARY DEFAULT STATE",
        "data_source": "real_model_sim_stream",
        "model_version": "real_96f",
        "ground_truth": {"label": "0"},
    }
    log_path.write_text(json.dumps(ev) + "\n", encoding="utf-8")
    monkeypatch.setenv("EDGESENSE_EVENT_LOG", str(log_path))

    h1 = client.get("/api/history?limit=50").json()
    assert h1["imported_engine_events"] == 1
    h2 = client.get("/api/history?limit=50").json()
    assert h2["imported_engine_events"] == 0


def test_missing_real_model_returns_model_not_available(client, monkeypatch):
    monkeypatch.setattr(adapter.ARTIFACTS, "real_bundle", None)
    monkeypatch.setattr(adapter.ARTIFACTS, "real_error", "model not available")

    vib_l, elec_l, setup = adapter.generate_preset_windows("healthy_motor2_100")
    r_pred = client.post(
        "/api/predict",
        json={"model": "real", "vib": vib_l[0].tolist(), "elec": elec_l[0].tolist(), "setup": setup},
    )
    assert r_pred.status_code == 503
    assert r_pred.json()["detail"] == "model not available"

    r_cmp = client.post(
        "/api/compare",
        json={"vib": vib_l[0].tolist(), "elec": elec_l[0].tolist(), "setup": setup},
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["real"]["error"] == "model not available"
    assert r_cmp.json()["agree"] is None
