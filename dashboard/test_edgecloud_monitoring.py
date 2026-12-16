import csv
import os
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from dashboard.server import app
from edgecloud.decision_engine import CSV_COLUMNS, EdgeSenseDecisionEngine


def _sample_payload(vib_peak: float = 1.2) -> dict:
    return {
        "features": {
            "vib_rms": 0.45,
            "vib_peak": vib_peak,
            "vib_crest": 2.6,
            "vib_kurtosis": 3.1,
            "vib_skew": 0.1,
            "vib_band_low": 0.2,
            "vib_band_high": 0.15,
            "vib_centroid": 120.0,
            "vib_entropy": 0.65,
            "vib_dom_freq": 50.0,
            "cur_rms": 4.2,
            "cur_unbalance": 0.02,
            "cur_thd": 0.03,
            "cur_sideband_ratio": 0.01,
            "volt_unbalance": 0.01,
            "shaft_hz": 25.0,
            "vib_h1": 0.3,
            "vib_h2": 0.1,
            "vib_h3": 0.05,
            "vib_bpfo_band": 0.02,
            "vib_bpfi_band": 0.02,
        },
        "simulation": {"label": 0, "fault": "normal"},
        "data_source": "synthetic",
    }


def test_csv_logging_append_and_missing_latency(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "decision_events.csv"
    monkeypatch.setenv("EDGESENSE_DECISION_CSV", str(csv_path))

    engine = EdgeSenseDecisionEngine()

    # 1. Local edge routing with unavailable cloud latency (9999.0 -> blank)
    with patch.object(engine, "inspect_system", return_value={"edge_cpu": 10.0, "cloud_latency_ms": 9999.0}):
        with patch("edgecloud.decision_engine.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {
                "processed_by": "LOCAL_EDGE",
                "is_anomaly": False,
                "confidence": 0.12,
                "inference_time_ms": 4.5,
            }
            engine.process_telemetry(_sample_payload())

    # 2. Azure cloud routing
    with patch.object(engine, "inspect_system", return_value={"edge_cpu": 10.0, "cloud_latency_ms": 35.2}):
        with patch("edgecloud.decision_engine.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {
                "processed_by": "AZURE_CLOUD",
                "is_anomaly": True,
                "confidence": 0.88,
                "inference_time_ms": 6.1,
            }
            engine.process_telemetry(_sample_payload())

    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = list(csv.DictReader(fh))
        assert len(reader) == 2
        assert list(reader[0].keys()) == CSV_COLUMNS
        assert reader[0]["cloud_latency_ms"] == ""
        assert reader[0]["processed_by"] == "LOCAL_EDGE"
        assert reader[0]["ground_truth"] == "0"
        assert reader[1]["cloud_latency_ms"] == "35.2"
        assert reader[1]["processed_by"] == "AZURE_CLOUD"
        assert reader[1]["is_anomaly"] == "True"


def test_edgecloud_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "decision_events.csv"
    monkeypatch.setenv("EDGESENSE_DECISION_CSV", str(csv_path))

    client = TestClient(app)

    # Empty CSV handling
    res_empty = client.get("/api/edgecloud/events")
    assert res_empty.status_code == 200
    assert res_empty.json()["events"] == []

    res_sum_empty = client.get("/api/edgecloud/summary")
    assert res_sum_empty.status_code == 200
    assert res_sum_empty.json()["total_predictions"] == 0

    # Populate 1 event
    engine = EdgeSenseDecisionEngine()
    with patch.object(engine, "inspect_system", return_value={"edge_cpu": 10.0, "cloud_latency_ms": 42.0}):
        with patch("edgecloud.decision_engine.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            mock_post.return_value.json.return_value = {
                "processed_by": "AZURE_CLOUD",
                "model_version": "real_96f",
                "is_anomaly": False,
                "confidence": 0.05,
                "inference_time_ms": 5.0,
            }
            payload = _sample_payload()
            payload.update({"data_source": "real", "model_mode": "real"})
            engine.process_telemetry(payload)

    res_events = client.get("/api/edgecloud/events?limit=10")
    assert res_events.status_code == 200
    assert len(res_events.json()["events"]) == 1

    res_sum = client.get("/api/edgecloud/summary")
    assert res_sum.status_code == 200
    data = res_sum.json()
    assert data["total_predictions"] == 1
    assert data["cloud_count"] == 1
    assert data["avg_cloud_latency_ms"] == 42.0
    assert data["latest_event"]["data_source"] == "real"
    assert data["latest_event"]["model_version"] == "real_96f"

    res_health = client.get("/api/edgecloud/health")
    assert res_health.status_code == 200
    assert "local_edge_available" in res_health.json()
    assert "azure_cloud_available" in res_health.json()
