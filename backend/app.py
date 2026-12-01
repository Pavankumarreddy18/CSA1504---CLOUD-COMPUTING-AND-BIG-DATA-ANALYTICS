"""
TrafficIQ v4.0 – Full-Stack Cloud, Big Data & AI Traffic Platform
Integrates:
- Real 48,204-row UCI Metro Interstate Traffic Dataset stream & ML training
- Optional TomTom Live Traffic Flow API (6 Bengaluru corridors)
- Live Bengaluru Weather via Open-Meteo API
- Optional Firebase Realtime Database cloud replication
- Date-partitioned HDFS JSONL storage + Python MapReduce engine
- Trained Random Forest, XGBoost & Temporal NN with confusion matrices
- OSRM street-snapped multi-hop Dijkstra & A* routing
"""

from __future__ import annotations

import asyncio
import csv
import io
import math
import random
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .cloud_sync import CLOUD_STATE, get_cloud_status, sync_to_firebase, update_cloud_config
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
    get_prediction_history,
    get_recent_records,
    get_road_timeseries,
    init_db,
    log_prediction,
    preview_hdfs_file,
    store_sensor_reading,
    store_sensor_readings_batch,
)
from .traffic_sources import fetch_tomtom_corridors, get_next_uci_tick

load_dotenv()

FRONTEND_DIR = Path(__file__).resolve().parent.parent

MONITORED_ROADS: Dict[str, Dict[str, Any]] = {
    "nh48": {"name": "NH-48 Tumkur Rd", "base_density": 34.0, "v_free": 84.0, "cap": 2400},
    "nh44": {"name": "NH-44 Bellary Rd", "base_density": 38.0, "v_free": 80.0, "cap": 2500},
    "mg": {"name": "MG Road", "base_density": 58.0, "v_free": 58.0, "cap": 2200},
    "omr": {"name": "Old Madras Rd", "base_density": 53.0, "v_free": 62.0, "cap": 2300},
    "hosur": {"name": "Hosur Elevated Rd", "base_density": 63.0, "v_free": 70.0, "cap": 2600},
    "orr": {"name": "Outer Ring Road", "base_density": 81.0, "v_free": 54.0, "cap": 3000},
}

_ROAD_STATE: Dict[str, float] = {rid: cfg["base_density"] for rid, cfg in MONITORED_ROADS.items()}

_WEATHER_CACHE: Dict[str, Any] = {
    "fetched_at": 0.0,
    "condition": "Clear",
    "temperature": 23.0,
    "humidity": 68,
    "wind_speed": 11.5,
    "source": "Cached",
}

ml_engine: Optional[TrafficMLEngine] = None
bg_task: Optional[asyncio.Task] = None


def _wmo_to_condition(code: int) -> str:
    if code in (0, 1):
        return "Clear"
    if code in (2, 3):
        return "Cloudy"
    if code in (45, 48):
        return "Fog"
    if code in (95, 96, 99):
        return "Storm"
    return "Rain"


def get_live_bengaluru_weather() -> Dict[str, Any]:
    now = time.time()
    if now - _WEATHER_CACHE["fetched_at"] < 600:
        return _WEATHER_CACHE

    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast"
            "?latitude=12.9716&longitude=77.5946"
            "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            timeout=3.5,
        )
        if r.status_code == 200:
            cur = r.json().get("current", {})
            _WEATHER_CACHE.update(
                {
                    "fetched_at": now,
                    "temperature": round(float(cur.get("temperature_2m", 24.0)), 1),
                    "humidity": int(cur.get("relative_humidity_2m", 68)),
                    "wind_speed": round(float(cur.get("wind_speed_10m", 11.0)), 1),
                    "condition": _wmo_to_condition(int(cur.get("weather_code", 0))),
                    "source": "Open-Meteo Live (Bengaluru)",
                }
            )
    except Exception:
        _WEATHER_CACHE["fetched_at"] = now - 300
    return _WEATHER_CACHE


def _diurnal_factor(hour: float) -> float:
    morning = math.exp(-0.5 * ((hour - 9.0) / 1.9) ** 2)
    evening = math.exp(-0.5 * ((hour - 18.5) / 2.2) ** 2)
    return 0.65 + 0.55 * max(morning, evening)


def _compute_physics_reading(rid: str, cfg: Dict[str, Any], weather: Dict[str, Any], hour_float: float) -> Dict[str, Any]:
    w_cond = weather["condition"].lower()
    w_pen = {"clear": 0.0, "cloudy": 3.0, "rain": 11.0, "fog": 13.0, "storm": 18.0}.get(w_cond, 0.0)
    target_density = min(96.0, max(12.0, cfg["base_density"] * _diurnal_factor(hour_float) + w_pen))

    prev = _ROAD_STATE.get(rid, cfg["base_density"])
    new_density = round(min(97.0, max(10.0, prev + 0.35 * (target_density - prev) + random.uniform(-1.8, 1.8))), 1)
    _ROAD_STATE[rid] = new_density

    w_speed_mult = {"clear": 1.0, "cloudy": 0.96, "rain": 0.80, "fog": 0.74, "storm": 0.65}.get(w_cond, 1.0)
    speed = round(max(8.0, min(95.0, cfg["v_free"] * (1.0 - new_density / 106.0) * w_speed_mult + random.uniform(-1.2, 1.2))), 1)
    veh_count = int(max(180, min(3000, (new_density / 100.0) * cfg["cap"] * (0.75 + 0.35 * (speed / cfg["v_free"])))))

    return {
        "road_id": rid,
        "road_name": cfg["name"],
        "vehicle_count": veh_count,
        "avg_speed": speed,
        "road_density": new_density,
        "weather": weather["condition"],
        "temperature": weather["temperature"],
        "humidity": weather["humidity"],
        "wind_speed": weather["wind_speed"],
    }


def _ingest_tick(also_alert: bool = False) -> Dict[str, Any]:
    weather = get_live_bengaluru_weather()
    mode = CLOUD_STATE.get("data_mode", "uci_replay")
    now_local = datetime.now()
    hour_float = now_local.hour + now_local.minute / 60.0

    readings_map: Optional[Dict[str, Dict[str, Any]]] = None
    if mode == "tomtom" and CLOUD_STATE.get("tomtom_api_key"):
        tt = fetch_tomtom_corridors(CLOUD_STATE["tomtom_api_key"])
        if tt:
            readings_map = {}
            for rid, cfg in MONITORED_ROADS.items():
                base = tt.get(rid) or _compute_physics_reading(rid, cfg, weather, hour_float)
                base.setdefault("weather", weather["condition"])
                base.setdefault("temperature", weather["temperature"])
                base.setdefault("humidity", weather["humidity"])
                base.setdefault("wind_speed", weather["wind_speed"])
                readings_map[rid] = base
    elif mode == "uci_replay":
        readings_map = get_next_uci_tick()

    if not readings_map:
        readings_map = {
            rid: _compute_physics_reading(rid, cfg, weather, hour_float)
            for rid, cfg in MONITORED_ROADS.items()
        }

    results = {}
    for rid, r in readings_map.items():
        stored = store_sensor_reading(
            road_id=r["road_id"],
            road_name=r["road_name"],
            vehicle_count=r["vehicle_count"],
            avg_speed=r["avg_speed"],
            road_density=r["road_density"],
            weather=r["weather"],
            temperature=r["temperature"],
            humidity=r["humidity"],
            wind_speed=r["wind_speed"],
            also_hdfs=True,
        )
        results[rid] = stored
        if also_alert and stored["congestion_level"] == "HIGH" and random.random() > 0.78:
            add_alert(
                level="high",
                road_id=rid,
                title=f"High Congestion — {r['road_name']}",
                message=f"Density at {r['road_density']}% ({r['avg_speed']} km/h, {r['vehicle_count']} veh/hr).",
            )

    sync_to_firebase(results, weather)
    return results


def _bootstrap_history() -> None:
    latest = get_latest_by_road()
    if len(latest) >= len(MONITORED_ROADS):
        return
    weather = get_live_bengaluru_weather()
    now_utc = datetime.now(timezone.utc)
    batch: List[Dict[str, Any]] = []
    for step in range(25, 0, -1):
        ts = now_utc - timedelta(minutes=step)
        local_dt = ts.astimezone()
        hf = local_dt.hour + local_dt.minute / 60.0
        for rid, cfg in MONITORED_ROADS.items():
            r = _compute_physics_reading(rid, cfg, weather, hf)
            r["timestamp_utc"] = ts
            batch.append(r)
    store_sensor_readings_batch(batch, also_hdfs=True)


async def _sensor_background_loop() -> None:
    tick = 0
    while True:
        try:
            _ingest_tick(also_alert=(tick % 6 == 0))
            tick += 1
        except Exception:
            pass
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_engine, bg_task
    init_db()
    ml_engine = TrafficMLEngine()
    _bootstrap_history()

    if not get_active_alerts(1):
        add_alert("high", "Heavy Congestion — Outer Ring Road (Silk Board)", "Queue length ~3.1 km during commute window. BTM Layout bypass recommended.", "orr")
        add_alert("medium", "Moderate Slowdown — Hosur Elevated Rd", "Merge bottleneck near Silk Board ramp. Avg speed ~29 km/h.", "hosur")
        add_alert("low", "NH-44 Airport Expy — Smooth Flow", "Clear conditions with free-flow average speed above 60 km/h.", "nh44")

    if not list_mapreduce_jobs(1):
        run_mapreduce_job("Startup HDFS Corridor Aggregation")

    bg_task = asyncio.create_task(_sensor_background_loop())
    yield
    if bg_task:
        bg_task.cancel()


app = FastAPI(title="TrafficIQ Cloud & AI Platform", version="4.0.0", lifespan=lifespan)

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


class CloudConfigRequest(BaseModel):
    firebase_url: Optional[str] = None
    tomtom_api_key: Optional[str] = None
    data_mode: Optional[str] = None


class RetrainRequest(BaseModel):
    dataset_source: str = "uci"


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "version": "4.0.0",
        "ml_ready": ml_engine is not None,
        "weather_source": _WEATHER_CACHE.get("source"),
        "cloud": get_cloud_status(),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/live-data")
def live_data():
    latest = get_latest_by_road()
    hdfs = get_hdfs_status()
    weather = get_live_bengaluru_weather()
    return {
        "sensors": latest,
        "weather": weather,
        "hdfs": hdfs,
        "cloud": get_cloud_status(),
        "timeseries": get_road_timeseries(25),
        "segments": get_map_segments(latest),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/cloud/config")
def get_cloud_cfg():
    return get_cloud_status()


@app.post("/api/cloud/config")
def set_cloud_cfg(req: CloudConfigRequest):
    return update_cloud_config(
        firebase_url=req.firebase_url,
        tomtom_api_key=req.tomtom_api_key,
        data_mode=req.data_mode,
    )


@app.get("/api/records")
def list_records(
    limit: int = Query(25, ge=5, le=100),
    road_id: str = Query("all"),
    congestion: str = Query("all"),
):
    return {"records": get_recent_records(limit=limit, road_id=road_id, congestion=congestion)}


@app.get("/api/hdfs/preview")
def hdfs_preview(path: str = Query(...)):
    return preview_hdfs_file(path, limit=12)


@app.post("/api/ingest")
def manual_ingest():
    latest = _ingest_tick(also_alert=True)
    return {"status": "ingested", "sensors": latest, "hdfs": get_hdfs_status(), "cloud": get_cloud_status()}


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
        rn = road_name.lower()
        road_id = (
            "nh48" if "nh-48" in rn or "nh48" in rn or "tumkur" in rn
            else "nh44" if "nh-44" in rn or "nh44" in rn or "bellary" in rn
            else "mg" if "mg" in rn
            else "omr" if "madras" in rn or "omr" in rn
            else "hosur" if "hosur" in rn
            else "orr" if "orr" in rn or "ring" in rn
            else rn.replace(" ", "_")[:16]
        )
        try:
            count = int(float(norm.get("vehicle_count") or norm.get("traffic_volume") or norm.get("vehicles") or norm.get("count") or 1200))
            speed = float(norm.get("avg_speed") or norm.get("speed") or 45.0)
            density = float(norm.get("road_density") or norm.get("density") or min(98, round(count / 28, 1)))
        except ValueError:
            continue

        batch.append(
            {
                "road_id": road_id,
                "road_name": road_name,
                "vehicle_count": count,
                "avg_speed": speed,
                "road_density": density,
                "weather": norm.get("weather") or norm.get("weather_main") or "clear",
            }
        )
        if len(batch) >= 500:
            break

    imported = store_sensor_readings_batch(batch, also_hdfs=True)
    if imported == 0:
        raise HTTPException(status_code=400, detail="No valid rows found. Expected columns: vehicle_count, speed, density.")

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


@app.post("/api/models/retrain")
def retrain_models(req: Optional[RetrainRequest] = None):
    if not ml_engine:
        raise HTTPException(status_code=503, detail="ML Engine initializing")
    source = req.dataset_source if req else "bangalore"
    metrics = ml_engine.train_all(dataset_source=source)
    return {"status": "retrained", "dataset_source": source, "metrics": metrics}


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


@app.get("/api/predictions/history")
def prediction_history():
    return {"history": get_prediction_history(10)}


@app.get("/api/route/nodes")
def route_nodes():
    return NODES


@app.post("/api/route")
def find_route(req: RouteRequest):
    latest = get_latest_by_road()
    return recommend_routes(
        source=req.source,
        target=req.target,
        algorithm=req.algorithm,
        live_congestion=latest,
    )


@app.get("/api/alerts")
def alerts():
    return {"alerts": get_active_alerts(8)}


@app.delete("/api/alerts/{alert_id}")
def dismiss_alert(alert_id: int):
    return {"dismissed": dismiss_alert_db(alert_id)}


@app.post("/api/alerts/clear")
def clear_alerts():
    return {"cleared": clear_alerts_db()}


@app.post("/api/mapreduce/run")
def trigger_mapreduce():
    return run_mapreduce_job("On-Demand HDFS Traffic Aggregation")


@app.get("/api/mapreduce/jobs")
def mapreduce_jobs():
    return {"jobs": list_mapreduce_jobs(8)}


@app.get("/api/analytics")
def analytics():
    with SessionLocal() as db:
        rows = db.query(SensorReading).order_by(SensorReading.id.desc()).limit(240).all()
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
        rows = db.query(SensorReading).order_by(SensorReading.id.desc()).limit(400).all()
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


app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
