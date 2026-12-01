"""
Automated pytest suite for TrafficIQ v4.0:
Covers FastAPI lifecycle, UCI 48k real dataset streaming, Cloud DB & HDFS,
ML inference + confusion matrices + UCI retraining, MapReduce, and Dijkstra/A* routing.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import app
from backend.routing import recommend_routes
from backend.traffic_sources import get_next_uci_tick, prepare_uci_training_df


def test_uci_dataset_loader():
    df = prepare_uci_training_df(max_rows=500)
    assert df is not None
    assert len(df) == 500
    assert set(["vehicle_count", "avg_speed", "road_density", "congestion_label"]).issubset(df.columns)

    tick = get_next_uci_tick()
    assert tick is not None
    assert set(tick.keys()) == {"nh48", "nh44", "mg", "omr", "hosur", "orr"}


def test_dijkstra_and_astar_routing():
    dijk = recommend_routes("airport", "electronic_city", algorithm="dijkstra")
    astar = recommend_routes("airport", "electronic_city", algorithm="astar")
    assert len(dijk["routes"]) >= 2
    assert len(astar["routes"]) >= 2
    assert dijk["routes"][0]["nodes"][0] == "airport"
    assert dijk["routes"][0]["nodes"][-1] == "electronic_city"
    assert dijk["routes"][0]["duration_min"] <= dijk["routes"][-1]["duration_min"]


def test_fastapi_endpoints():
    with TestClient(app) as client:
        # Health & static frontend
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["ml_ready"] is True

        assert client.get("/").status_code == 200

        # Live data & DB explorer
        r_live = client.get("/api/live-data")
        assert r_live.status_code == 200
        live = r_live.json()
        assert len(live["sensors"]) == 6
        assert live["hdfs"]["hdfs_records"] > 0

        r_rec = client.get("/api/records?limit=10&road_id=all&congestion=all")
        assert r_rec.status_code == 200
        assert len(r_rec.json()["records"]) > 0

        # Cloud config mode switching
        r_cfg = client.post("/api/cloud/config", json={"data_mode": "uci_replay"})
        assert r_cfg.status_code == 200
        assert r_cfg.json()["data_mode"] == "uci_replay"

        # ML metrics & prediction across all 3 models
        r_met = client.get("/api/models/metrics")
        assert r_met.status_code == 200
        assert "confusion_matrix" in r_met.json()["models"]["xgb"]

        for mdl in ("rf", "xgb", "lstm"):
            r_pred = client.post(
                "/api/predict",
                json={
                    "vehicle_count": 1950,
                    "avg_speed": 24.0,
                    "road_density": 76.0,
                    "time_of_day": "evening_peak",
                    "weather": "rain",
                    "prev_congestion": "high",
                    "model": mdl,
                },
            )
            assert r_pred.status_code == 200
            pj = r_pred.json()
            assert pj["congestion_level"] in ("LOW", "MEDIUM", "HIGH")
            assert len(pj["hourly_forecast"]) == 24

        # MapReduce execution
        r_mr = client.post("/api/mapreduce/run")
        assert r_mr.status_code == 200
        assert r_mr.json()["records_processed"] > 0

        # Routing endpoint
        r_rt = client.post(
            "/api/route",
            json={"source": "whitefield", "target": "majestic", "algorithm": "astar"},
        )
        assert r_rt.status_code == 200
        assert len(r_rt.json()["routes"]) >= 1

        # CSV export
        r_exp = client.get("/api/export-csv")
        assert r_exp.status_code == 200
        assert "road_name" in r_exp.text
