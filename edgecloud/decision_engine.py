import csv
import fcntl
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import requests

# --- CONFIGURATION THRESHOLDS ---
LOCAL_EDGE_URL = os.getenv("LOCAL_EDGE_URL", "http://localhost:8001/predict")
CLOUD_URL = os.getenv("CLOUD_URL", "http://20.204.11.46:8002/predict")
DEFAULT_SIMULATION_DATA = Path(__file__).resolve().parent.parent / "edgesense_ml" / "simulated_features.csv"
if not DEFAULT_SIMULATION_DATA.is_file():
    DEFAULT_SIMULATION_DATA = Path(__file__).resolve().parent / "edgesense_ml" / "simulated_features.csv"
DEFAULT_DECISION_CSV = Path(__file__).resolve().parent.parent / "data" / "decision_events.csv"
DEFAULT_LOCK_FILE = Path(__file__).resolve().parent.parent / "data" / ".decision_engine.lock"
SIMULATION_METADATA = {"label", "fault", "severity", "speed", "condition", "hum"}

FEATURE_COLUMNS = [
    "vib_rms",
    "vib_peak",
    "vib_crest",
    "vib_kurtosis",
    "vib_skew",
    "vib_band_low",
    "vib_band_high",
    "vib_centroid",
    "vib_entropy",
    "vib_dom_freq",
    "cur_rms",
    "cur_unbalance",
    "cur_thd",
    "cur_sideband_ratio",
    "volt_unbalance",
    "shaft_hz",
    "vib_h1",
    "vib_h2",
    "vib_h3",
    "vib_bpfo_band",
    "vib_bpfi_band",
]

CSV_COLUMNS = [
    "timestamp",
    *FEATURE_COLUMNS,
    "is_anomaly",
    "confidence",
    "ground_truth",
    "processed_by",
    "routing_target",
    "routing_reason",
    "cloud_latency_ms",
    "inference_time_ms",
    "total_roundtrip_ms",
    "data_source",
]

MAX_LATENCY_THRESHOLD_MS = 100.0  # If Cloud latency > 100ms, fall back to Local
EMERGENCY_VIB_THRESHOLD = 9.0    # Critical emergency -> Immediate local safety action


class NetworkProbe:
    """Measures connection latency to target host."""
    @staticmethod
    def measure_latency(url: str, timeout: float = 0.5) -> float:
        try:
            start = time.time()
            res = requests.get(url.replace("/predict", "/"), timeout=timeout)
            if res.status_code == 200:
                return (time.time() - start) * 1000.0
        except Exception:
            pass
        return 9999.0  # Unreachable or high lag


class EdgeSenseDecisionEngine:
    def inspect_system(self) -> dict[str, float]:
        cpu_usage = psutil.cpu_percent(interval=None)
        cloud_latency = NetworkProbe.measure_latency(CLOUD_URL, timeout=0.5)
        return {
            "edge_cpu": cpu_usage,
            "cloud_latency_ms": cloud_latency
        }

    @staticmethod
    def prediction_event(
        sensor_payload: dict[str, Any],
        prediction: dict[str, Any],
        cloud_latency_ms: float,
        total_round_trip_time_ms: float,
        routing_decision: str,
        routing_reason: str,
    ) -> dict[str, Any]:
        simulation = sensor_payload.get("simulation")
        data_source = sensor_payload.get("data_source")
        if data_source not in {"synthetic", "real"}:
            data_source = "synthetic" if isinstance(simulation, dict) and "label" in simulation else "real"

        measured_cloud_latency = (
            round(cloud_latency_ms, 2) if cloud_latency_ms < 9999.0 else None
        )
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "features": dict(sensor_payload.get("features", {})),
            "anomaly_detected": prediction.get("is_anomaly"),
            "anomaly_probability": prediction.get("confidence"),
            "processing_location": prediction.get("processed_by"),
            "cloud_latency_ms": measured_cloud_latency,
            "inference_time_ms": prediction.get("inference_time_ms"),
            "total_round_trip_time_ms": round(total_round_trip_time_ms, 2),
            "routing_decision": routing_decision,
            "routing_reason": routing_reason,
            "data_source": data_source,
            "ground_truth": simulation if data_source == "synthetic" else None,
        }

    @staticmethod
    def _log_event(event: dict[str, Any]) -> None:
        log_path = os.getenv("EDGESENSE_EVENT_LOG")
        if not log_path:
            return
        try:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, allow_nan=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _log_csv_event(event: dict[str, Any]) -> None:
        csv_env = os.getenv("EDGESENSE_DECISION_CSV")
        csv_path = Path(csv_env) if csv_env else DEFAULT_DECISION_CSV
        try:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            features = event.get("features") or {}
            gt = event.get("ground_truth")
            if isinstance(gt, dict):
                gt_val = gt.get("label", "")
            elif gt is not None:
                gt_val = gt
            else:
                gt_val = ""

            cloud_lat = event.get("cloud_latency_ms")
            if cloud_lat is None or (isinstance(cloud_lat, (int, float)) and cloud_lat >= 9999.0):
                cloud_lat_str = ""
            else:
                cloud_lat_str = cloud_lat

            row = {
                "timestamp": event.get("timestamp", ""),
                **{col: features.get(col, "") for col in FEATURE_COLUMNS},
                "is_anomaly": "" if event.get("anomaly_detected") is None else event.get("anomaly_detected"),
                "confidence": "" if event.get("anomaly_probability") is None else event.get("anomaly_probability"),
                "ground_truth": "" if gt_val is None else gt_val,
                "processed_by": event.get("processing_location") or "",
                "routing_target": event.get("routing_decision") or "",
                "routing_reason": event.get("routing_reason") or "",
                "cloud_latency_ms": cloud_lat_str,
                "inference_time_ms": "" if event.get("inference_time_ms") is None else event.get("inference_time_ms"),
                "total_roundtrip_ms": "" if event.get("total_round_trip_time_ms") is None else event.get("total_round_trip_time_ms"),
                "data_source": event.get("data_source") or "",
            }

            with csv_path.open("a", encoding="utf-8", newline="") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    fh.seek(0, os.SEEK_END)
                    write_header = fh.tell() == 0
                    writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(row)
                    fh.flush()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass

    @staticmethod
    def _attach_event(
        prediction: dict[str, Any],
        sensor_payload: dict[str, Any],
        cloud_latency_ms: float,
        total_round_trip_time_ms: float,
        routing_decision: str,
        routing_reason: str,
    ) -> dict[str, Any]:
        event = EdgeSenseDecisionEngine.prediction_event(
            sensor_payload,
            prediction,
            cloud_latency_ms,
            total_round_trip_time_ms,
            routing_decision,
            routing_reason,
        )
        prediction["event"] = event
        EdgeSenseDecisionEngine._log_event(event)
        EdgeSenseDecisionEngine._log_csv_event(event)
        return prediction

    def process_telemetry(self, sensor_payload: dict[str, Any]) -> dict[str, Any]:
        metrics = self.inspect_system()
        cloud_lat = metrics["cloud_latency_ms"]
        vib = sensor_payload.get("features", {}).get("vib_peak", 0.0)

        reasoning = ""
        target = "AZURE_CLOUD"

        # --- EVALUATION LOGIC (CLOUD-FIRST PATTERN) ---
        
        # RULE 1: Critical Emergency (Local Safety First)
        if vib >= EMERGENCY_VIB_THRESHOLD:
            target = "LOCAL_EDGE"
            reasoning = f"CRITICAL EMERGENCY (Vib {vib} >= {EMERGENCY_VIB_THRESHOLD}) -> Immediate local safety action (0ms WAN lag)"

        # RULE 2: Degraded Network / High Latency
        elif cloud_lat >= 9999.0 or cloud_lat > MAX_LATENCY_THRESHOLD_MS:
            target = "LOCAL_EDGE"
            reasoning = f"NETWORK DEGRADED (Cloud Lag {round(cloud_lat, 1)}ms > {MAX_LATENCY_THRESHOLD_MS}ms) -> Local Edge Fallback"

        # RULE 3: Default State (Primary Cloud Processing)
        else:
            target = "AZURE_CLOUD"
            reasoning = "PRIMARY DEFAULT STATE -> Data routed directly to Azure Cloud"

        # --- EXECUTION ---
        start_exec = time.perf_counter()
        
        if target == "AZURE_CLOUD":
            try:
                res = requests.post(CLOUD_URL, json=sensor_payload, timeout=0.8)
                res.raise_for_status()
                out = res.json()
                total_round_trip_time_ms = (time.perf_counter() - start_exec) * 1000
                out["routing_target"] = "AZURE_CLOUD"
                out["decision_reasoning"] = reasoning
                out["cloud_latency_ms"] = round(cloud_lat, 2) if cloud_lat < 9999.0 else None
                out["total_roundtrip_ms"] = round(total_round_trip_time_ms, 2)
                return self._attach_event(
                    out,
                    sensor_payload,
                    cloud_lat,
                    total_round_trip_time_ms,
                    "AZURE_CLOUD",
                    reasoning,
                )
            except requests.RequestException as e:
                target = "LOCAL_EDGE (FALLBACK)"
                reasoning += " | [AZURE REQUEST FAILED -> AUTOMATIC EDGE FALLBACK]"

        # Process on Local Edge
        try:
            res = requests.post(LOCAL_EDGE_URL, json=sensor_payload, timeout=1.0)
            res.raise_for_status()
            out = res.json()
            total_round_trip_time_ms = (time.perf_counter() - start_exec) * 1000
            out["routing_target"] = target
            out["decision_reasoning"] = reasoning
            out["cloud_latency_ms"] = round(cloud_lat, 2) if cloud_lat < 9999.0 else None
            out["total_roundtrip_ms"] = round(total_round_trip_time_ms, 2)
            route = "LOCAL_EDGE_FALLBACK" if target == "LOCAL_EDGE (FALLBACK)" else "LOCAL_EDGE"
            return self._attach_event(
                out, sensor_payload, cloud_lat, total_round_trip_time_ms, route, reasoning
            )
        except requests.RequestException as e:
            error = {
                "processed_by": "ERROR",
                "decision_reasoning": f"Local Edge unavailable: {e}",
                "cloud_latency_ms": round(cloud_lat, 2) if cloud_lat < 9999.0 else None,
            }
            route = "LOCAL_EDGE_FALLBACK" if target == "LOCAL_EDGE (FALLBACK)" else "LOCAL_EDGE"
            return self._attach_event(
                error,
                sensor_payload,
                cloud_lat,
                (time.perf_counter() - start_exec) * 1000,
                route,
                reasoning,
            )

def simulation_payload(row: dict[str, str]) -> dict[str, Any]:
    metadata = {name: row[name] for name in SIMULATION_METADATA}
    features = {
        name: float(value)
        for name, value in row.items()
        if name not in SIMULATION_METADATA
    }
    return {"features": features, "simulation": metadata, "data_source": "synthetic"}


def _acquire_instance_lock(lock_path: Path = DEFAULT_LOCK_FILE):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


def run_simulation(source: Path, interval: float, limit: int, loop: bool = False) -> None:
    lock_fh = _acquire_instance_lock()
    if lock_fh is None:
        print("Another EdgeSense decision engine instance is already running.", file=sys.stderr)
        sys.exit(1)

    engine = EdgeSenseDecisionEngine()
    print("EdgeSense live simulation replay (synthetic data; one CSV row represents a 1-second window)")
    print(f"Source: {source}")
    print(f"Cloud latency limit: {MAX_LATENCY_THRESHOLD_MS} ms")

    try:
        iteration = 0
        while True:
            with source.open(newline="") as stream:
                rows = csv.DictReader(stream)
                for row in rows:
                    iteration += 1
                    started = time.monotonic()
                    payload = simulation_payload(row)
                    out = engine.process_telemetry(payload)
                    print(json.dumps(out["event"], allow_nan=False))
                    if limit and iteration >= limit:
                        return
                    time.sleep(max(0.0, interval - (time.monotonic() - started)))
            if not loop:
                break
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except Exception:
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Replay simulated EdgeSense pump telemetry in real time.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SIMULATION_DATA)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between simulated windows")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many rows (0 means the whole file)")
    parser.add_argument("--loop", action="store_true", help="loop continuously over the source CSV")
    arguments = parser.parse_args()
    if arguments.interval < 0 or arguments.limit < 0:
        parser.error("--interval and --limit must be non-negative")
    run_simulation(arguments.source, arguments.interval, arguments.limit, loop=arguments.loop)