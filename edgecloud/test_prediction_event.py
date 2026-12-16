import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from decision_engine import (
    REAL_FEATURE_COUNT,
    REAL_BASELINES,
    REAL_FEATURE_NAMES,
    REAL_SCALE_FREE,
    EdgeSenseDecisionEngine,
    get_active_mode,
    load_telemetry_rows,
    real_model_sim_payload,
    simulation_payload,
)
from ml_service import PredictionRequest, predict


ROOT = Path(__file__).resolve().parents[1]


class PredictionEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self._event_log_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._event_log_dir.cleanup)
        event_csv = Path(self._event_log_dir.name) / "decision_events.csv"
        env_patch = patch.dict("os.environ", {"EDGESENSE_DECISION_CSV": str(event_csv)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_simulated_row_adapts_and_normalizes_to_real_model_features(self):
        source = ROOT / "edgesense_ml" / "simulated_features.csv"
        with source.open(newline="") as stream:
            row = next(csv.DictReader(stream))
        payload = real_model_sim_payload(row)

        self.assertEqual(len(payload["features"]), REAL_FEATURE_COUNT)
        self.assertEqual(list(payload["features"]), REAL_FEATURE_NAMES)
        self.assertEqual(payload["model_mode"], "real")
        self.assertEqual(payload["data_source"], "real_model_sim_stream")
        self.assertTrue(payload["features_normalized"])
        baseline = REAL_BASELINES[("Motor-2", "75")]
        for name in REAL_FEATURE_NAMES:
            source_feature = name if name in row else name.split("_", 1)[1]
            value = float(row[source_feature])
            if name not in REAL_SCALE_FREE:
                median, iqr = baseline[name]
                denominator = iqr if iqr != 0 else abs(median) + 1e-12
                value = (value - median) / denominator
            self.assertAlmostEqual(payload["features"][name], value)

    def test_simulated_rows_load_without_nln_feature_table(self):
        rows = load_telemetry_rows()
        self.assertGreater(len(rows), 0)
        self.assertEqual(get_active_mode(), "real_model_sim_stream")

    def test_real_model_service_does_not_normalize_engine_payload_twice(self):
        with (ROOT / "edgesense_ml" / "simulated_features.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        payload = real_model_sim_payload(row)
        normalized_result = predict(PredictionRequest(**payload))
        self.assertEqual(normalized_result["model_version"], "real_96f")

        baseline = REAL_BASELINES[("Motor-2", "75")]
        unnormalized_features = {}
        for name, value in payload["features"].items():
            if name not in REAL_SCALE_FREE:
                median, iqr = baseline[name]
                denominator = iqr if iqr != 0 else abs(median) + 1e-12
                value = value * denominator + median
            unnormalized_features[name] = value
        raw_result = predict(PredictionRequest(
            features=unnormalized_features,
            setup="Motor-2",
            speed="75",
            model_mode="real",
        ))
        self.assertEqual(normalized_result["confidence"], raw_result["confidence"])


    def test_all_simulation_csv_features_are_finite_numbers(self):
        source = ROOT / "edgesense_ml" / "simulated_features.csv"
        with source.open(newline="") as stream:
            for row_number, row in enumerate(csv.DictReader(stream), start=2):
                try:
                    features = simulation_payload(row)["features"]
                except (TypeError, ValueError) as exc:
                    self.fail(f"Invalid feature in simulated_features.csv row {row_number}: {exc}")
                self.assertTrue(
                    all(math.isfinite(value) for value in features.values()),
                    f"Non-finite feature in simulated_features.csv row {row_number}",
                )

    def test_synthetic_prediction_contains_all_features_and_ground_truth(self):
        source = ROOT / "edgesense_ml" / "simulated_features.csv"
        with source.open(newline="") as stream:
            row = next(csv.DictReader(stream))
        payload = simulation_payload(row)

        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "processed_by": "AZURE_CLOUD",
            "model_version": "synthetic_21f",
            "is_anomaly": True,
            "confidence": 0.91,
            "inference_time_ms": 12.5,
        }
        engine = EdgeSenseDecisionEngine()
        engine.inspect_system = Mock(return_value={"edge_cpu": 0.0, "cloud_latency_ms": 25.0})

        with patch("decision_engine.requests.post", return_value=response) as post:
            result = engine.process_telemetry(payload)

        self.assertIn("20.204.11.46:8002/predict", post.call_args.args[0])
        event = result["event"]
        expected_feature_names = set(row) - {
            "label", "fault", "severity", "speed", "condition", "hum"
        }
        self.assertEqual(set(event["features"]), expected_feature_names)
        self.assertEqual(len(event["features"]), 21)
        self.assertEqual(event["data_source"], "synthetic")
        self.assertEqual(event["ground_truth"]["label"], row["label"])
        self.assertEqual(event["processing_location"], "AZURE_CLOUD")
        self.assertEqual(event["model_version"], "synthetic_21f")
        self.assertTrue(event["anomaly_detected"])
        self.assertEqual(event["anomaly_probability"], 0.91)
        self.assertEqual(event["cloud_latency_ms"], 25.0)
        self.assertEqual(event["inference_time_ms"], 12.5)
        self.assertIsNotNone(event["total_round_trip_time_ms"])
        self.assertEqual(event["routing_decision"], "AZURE_CLOUD")

    def test_cloud_request_failure_falls_back_to_edge(self):
        payload = {
            "features": {"vib_peak": 1.0},
            "data_source": "real",
        }
        edge_response = Mock()
        edge_response.raise_for_status.return_value = None
        edge_response.json.return_value = {
            "processed_by": "LOCAL_EDGE",
            "is_anomaly": False,
            "confidence": 0.12,
            "inference_time_ms": 8.0,
        }
        engine = EdgeSenseDecisionEngine()
        engine.inspect_system = Mock(return_value={"edge_cpu": 0.0, "cloud_latency_ms": 25.0})

        with patch(
            "decision_engine.requests.post",
            side_effect=[requests.ConnectionError("cloud unavailable"), edge_response],
        ) as post:
            result = engine.process_telemetry(payload)

        self.assertEqual(post.call_count, 2)
        self.assertIn("20.204.11.46:8002/predict", post.call_args_list[0].args[0])
        self.assertIn("localhost:8001/predict", post.call_args_list[1].args[0])
        event = result["event"]
        self.assertEqual(event["processing_location"], "LOCAL_EDGE")
        self.assertEqual(event["routing_decision"], "LOCAL_EDGE_FALLBACK")
        self.assertIn("AUTOMATIC EDGE FALLBACK", event["routing_reason"])

    def test_real_event_has_no_ground_truth_and_unavailable_latency_is_null(self):
        payload = {
            "features": {"vib_peak": 1.0},
            "data_source": "real",
        }
        event = EdgeSenseDecisionEngine.prediction_event(
            payload,
            {
                "processed_by": "LOCAL_EDGE",
                "model_version": "real_96f",
                "is_anomaly": False,
                "confidence": 0.12,
                "inference_time_ms": 8.0,
            },
            cloud_latency_ms=9999.0,
            total_round_trip_time_ms=9.0,
            routing_decision="LOCAL_EDGE",
            routing_reason="Cloud unavailable",
        )

        self.assertEqual(event["data_source"], "real")
        self.assertIsNone(event["ground_truth"])
        self.assertIsNone(event["cloud_latency_ms"])
        self.assertEqual(event["processing_location"], "LOCAL_EDGE")
        self.assertEqual(event["model_version"], "real_96f")
        self.assertEqual(event["routing_reason"], "Cloud unavailable")
        self.assertTrue(event["timestamp"].endswith("+00:00"))

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "decision_events.csv"
            with patch.dict("os.environ", {"EDGESENSE_DECISION_CSV": str(csv_path)}):
                EdgeSenseDecisionEngine._log_csv_event(event)
            with csv_path.open(newline="") as stream:
                logged = next(csv.DictReader(stream))
        self.assertEqual(logged["data_source"], "real")
        self.assertEqual(logged["model_version"], "real_96f")


if __name__ == "__main__":
    unittest.main()
