"""
TrafficIQ v3.0 – FastAPI Full-Stack Backend
Serves REST APIs for Module 1 (IoT Ingestion & HDFS Storage),
Module 2 (Real ML Prediction with Random Forest, XGBoost, Temporal MLP),
Module 3 (Dijkstra / A* Routing on Bangalore Road Graph & Alerts),
Hadoop MapReduce Execution, CSV Upload/Export, and Static Frontend Hosting.
"""

from __future__ import annotations

import asyncio
import csv
import io
import random
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .mapreduce import list_mapreduce_jobs, run_mapreduce_job
from .ml_engine import TrafficMLEngine
from .routing import NODES, get_map_segments, recommend_routes
from .storage import (
    SensorReading,
    SessionLocal,
    add_alert,
    clear_alerts_db,
    dismiss_alert_db,
    get_active_alerts,
    get_hdfs_status,
    get_latest_by_road,
    init_db,
    log_prediction,
    store_sensor_reading,
    store_sensor_readings_batch,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent

MONITORED_ROADS = {
    "nh48": {"name": "NH-48 Highway", "count": (800, 1550), "speed": (52, 88), "density": (18, 52)},
    "mg": {"name": "MG Road", "count": (1200, 2250), "speed": (22, 50), "density": (52, 78)},
    "orr": {"name": "Outer Ring Road", "count": (1850, 2850), "speed": (9, 32), "density": (70, 96)},
}

WEATHER_POOL = [
    ("Clear", 29.0, 56, 10.0),
    ("Cloudy", 25.0, 68, 14.0),
    ("Rain", 21.0, 88, 22.0),
    ("Fog", 22.0, 84, 6.0),
]

ml_engine: Optional[TrafficMLEngine] = None
bg_task: Optional[asyncio.Task] = None


def _ingest_tick(also_alert: bool = False) -> Dict[str, Any]:
    w_cond, temp, humid, wind = random.choices(WEATHER_POOL, weights=[0.55, 0.25, 0.14, 0.06])[0]
    results = {}
    for rid, cfg in MONITORED_ROADS.items():
        cnt = random.randint(*cfg["count"])
        spd = round(random.uniform(*cfg["speed"]), 1)
        den = round(random.uniform(*cfg["density"]), 1)
        rec = store_sensor_reading(
            road_id=rid,
            road_name=cfg["name"],
            vehicle_count=cnt,
            avg_speed=spd,
            road_density=den,
            weather=w_cond,
            temperature=temp + random.uniform(-1.5, 1.5),
            humidity=humid + random.randint(-4, 4),
            wind_speed=wind + random.uniform(-2, 3),
            also_hdfs=True,
        )
        results[rid] = rec
        if also_alert and rec["congestion_level"] == "HIGH" and random.random() > 0.65:
            add_alert(
                level="high",
                road_id=rid,
                title=f"High Congestion Detected — {cfg['name']}",
                message=f"Density reached {den}% with avg speed {spd} km/h ({cnt} veh/hr). Alternate route advised.",
            )
    return results


async def _sensor_background_loop() -> None:
    tick = 0
    while True:
        try:
            _ingest_tick(also_alert=(tick % 4 == 0))
            tick += 1
        except Exception:
            pass
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_engine, bg_task
    init_db()
    ml_engine = TrafficMLEngine()

    # Seed initial readings & alerts if DB is empty
    if not get_latest_by_road():
        for _ in range(5):
            _ingest_tick(also_alert=False)
        add_alert("high", "Heavy Congestion — ORR Silk Board Junction", "Vehicles backed up 3.2 km. Delay ~42 min. BTM Layout bypass recommended.", "orr")
        add_alert("medium", "Moderate Slowdown — MG Road near Brigade Road", "Signal optimization in progress. Expected clearance in 15 min.", "mg")
        add_alert("low", "NH-48 — Traffic Flowing Smoothly", "Average speed 68 km/h. Optimal conditions for travel.", "nh48")
        run_mapreduce_job("Initial HDFS Traffic Aggregation")

    bg_task = asyncio.create_task(_sensor_background_loop())
    yield
    if bg_task:
        bg_task.cancel()


app = FastAPI(title="TrafficIQ Cloud & AI Platform", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    vehicle_count: int
    avg_speed: float
    road_density: float
    time_of_day: str = "midday"
    weather: str = "clear"
    prev_congestion: str = "medium"
    model: str = "rf"


class RouteRequest(BaseModel):
    source: str
    target: str
    algorithm: str = "dijkstra"


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "version": "3.0.0",
        "ml_ready": ml_engine is not None,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/live-data")
def live_data():
    latest = get_latest_by_road()
    hdfs = get_hdfs_status()
    return {
        "sensors": latest,
        "hdfs": hdfs,
        "segments": get_map_segments(latest),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/ingest")
def manual_ingest():
    latest = _ingest_tick(also_alert=True)
    hdfs = get_hdfs_status()
    return {"status": "ingested", "sensors": latest, "hdfs": hdfs}


@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    content = (await file.read()).decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(content))
    batch: List[Dict[str, Any]] = []

    for row in reader:
        norm = {k.strip().lower(): v.strip() for k, v in row.items() if k}
        road_name = norm.get("road") or norm.get("road_name") or norm.get("junction") or "Uploaded Road"
        road_id = (
            "nh48" if "nh" in road_name.lower()
            else "mg" if "mg" in road_name.lower()
            else "orr" if ("orr" in road_name.lower() or "ring" in road_name.lower())
            else road_name.lower().replace(" ", "_")[:16]
        )
        try:
            count = int(float(norm.get("vehicle_count") or norm.get("traffic_volume") or norm.get("vehicles") or norm.get("count") or 1200))
            speed = float(norm.get("avg_speed") or norm.get("speed") or 45.0)
            density = float(norm.get("road_density") or norm.get("density") or min(98, round(count / 28, 1)))
        except ValueError:
            continue

        weather = norm.get("weather") or norm.get("weather_main") or "clear"
        batch.append(
            {
                "road_id": road_id,
                "road_name": road_name,
                "vehicle_count": count,
                "avg_speed": speed,
                "road_density": density,
                "weather": weather,
            }
        )
        if len(batch) >= 500:
            break

    imported = store_sensor_readings_batch(batch, also_hdfs=True)
    if imported == 0:
        raise HTTPException(status_code=400, detail="No valid rows found. Expected columns like vehicle_count, speed, density.")

    mr = run_mapreduce_job(f"CSV Batch Aggregation ({file.filename})")
    return {
        "status": "uploaded",
        "filename": file.filename,
        "records_imported": imported,
        "mapreduce_job": mr,
        "hdfs": get_hdfs_status(),
    }


@app.get("/api/hdfs/status")
def hdfs_status():
    return get_hdfs_status()


@app.get("/api/models/metrics")
def model_metrics():
    if not ml_engine:
        raise HTTPException(status_code=503, detail="ML Engine initializing")
    return ml_engine.metrics


@app.post("/api/predict")
def predict(req: PredictRequest):
    if not ml_engine:
        raise HTTPException(status_code=503, detail="ML Engine initializing")

    result = ml_engine.predict(
        vehicle_count=req.vehicle_count,
        avg_speed=req.avg_speed,
        road_density=req.road_density,
        time_of_day=req.time_of_day,
        weather=req.weather,
        prev_congestion=req.prev_congestion,
        model_key=req.model,
    )
    log_prediction(
        model_name=req.model,
        vehicle_count=req.vehicle_count,
        avg_speed=req.avg_speed,
        road_density=req.road_density,
        time_of_day=req.time_of_day,
        weather=req.weather,
        predicted_level=result["congestion_level"],
        congestion_score=result["congestion_score"],
        confidence=result["confidence"],
    )
    return result


@app.get("/api/route/nodes")
def route_nodes():
    return NODES


@app.post("/api/route")
def find_route(req: RouteRequest):
    latest = get_latest_by_road()
    res = recommend_routes(
        source=req.source,
        target=req.target,
        algorithm=req.algorithm,
        live_congestion=latest,
    )
    return res


@app.get("/api/alerts")
def alerts():
    return {"alerts": get_active_alerts(8)}


@app.delete("/api/alerts/{alert_id}")
def dismiss_alert(alert_id: int):
    ok = dismiss_alert_db(alert_id)
    return {"dismissed": ok}


@app.post("/api/alerts/clear")
def clear_alerts():
    cleared = clear_alerts_db()
    return {"cleared": cleared}


@app.post("/api/mapreduce/run")
def trigger_mapreduce():
    return run_mapreduce_job("On-Demand HDFS Traffic Aggregation")


@app.get("/api/mapreduce/jobs")
def mapreduce_jobs():
    return {"jobs": list_mapreduce_jobs(8)}


@app.get("/api/analytics")
def analytics():
    with SessionLocal() as db:
        rows = db.query(SensorReading).order_by(SensorReading.id.desc()).limit(150).all()
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        by_road: Dict[str, List[float]] = {}
        for r in rows:
            counts[r.congestion_level] = counts.get(r.congestion_level, 0) + 1
            by_road.setdefault(r.road_id, []).append(r.avg_speed)

        road_avg_speeds = {k: round(sum(v) / len(v), 1) for k, v in by_road.items()}
    return {
        "congestion_distribution": counts,
        "road_avg_speeds": road_avg_speeds,
        "model_metrics": ml_engine.metrics if ml_engine else {},
        "mapreduce_jobs": list_mapreduce_jobs(6),
    }


@app.get("/api/export-csv")
def export_csv():
    with SessionLocal() as db:
        rows = db.query(SensorReading).order_by(SensorReading.id.desc()).limit(300).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "road_id", "road_name", "vehicle_count", "avg_speed_kmh", "road_density_pct", "weather", "temperature_c", "congestion_level", "timestamp"])
    for r in rows:
        writer.writerow([r.id, r.road_id, r.road_name, r.vehicle_count, r.avg_speed, r.road_density, r.weather, r.temperature, r.congestion_level, r.timestamp.isoformat()])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=traffic_cloud_export_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"},
    )


# Serve static frontend files cleanly
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
