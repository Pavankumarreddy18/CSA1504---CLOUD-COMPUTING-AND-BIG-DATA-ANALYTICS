"""
Cloud Storage & HDFS-Partitioned Persistence Layer.
Combines SQLAlchemy (real-time telemetry, predictions, alerts, MapReduce jobs)
with Hive/HDFS-style date-partitioned JSONL files on disk.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    func,
)
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HDFS_ROOT = BASE_DIR / "hdfs_store"
HDFS_TRAFFIC = HDFS_ROOT / "traffic"
HDFS_AGG = HDFS_ROOT / "aggregated"

DATA_DIR.mkdir(parents=True, exist_ok=True)
HDFS_TRAFFIC.mkdir(parents=True, exist_ok=True)
HDFS_AGG.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "traffic_cloud.db"
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False, "timeout": 15},
    echo=False,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, index=True)
    road_id = Column(String(32), index=True, nullable=False)
    road_name = Column(String(64), nullable=False)
    vehicle_count = Column(Integer, nullable=False)
    avg_speed = Column(Float, nullable=False)
    road_density = Column(Float, nullable=False)
    weather = Column(String(32), default="clear")
    temperature = Column(Float, default=24.0)
    humidity = Column(Integer, default=65)
    wind_speed = Column(Float, default=12.0)
    congestion_level = Column(String(16), nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(32), nullable=False)
    vehicle_count = Column(Integer, nullable=False)
    avg_speed = Column(Float, nullable=False)
    road_density = Column(Float, nullable=False)
    time_of_day = Column(String(32), nullable=False)
    weather = Column(String(32), nullable=False)
    predicted_level = Column(String(16), nullable=False)
    congestion_score = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class TrafficAlert(Base):
    __tablename__ = "traffic_alerts"

    id = Column(Integer, primary_key=True, index=True)
    level = Column(String(16), nullable=False)
    road_id = Column(String(32), nullable=True)
    title = Column(String(128), nullable=False)
    message = Column(Text, nullable=False)
    active = Column(Integer, default=1)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)


class MapReduceJob(Base):
    __tablename__ = "mapreduce_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(32), unique=True, nullable=False)
    task_name = Column(String(128), nullable=False)
    records_processed = Column(Integer, default=0)
    duration_ms = Column(Float, default=0.0)
    status = Column(String(24), default="Done")
    node = Column(String(32), default="DataNode-1")
    output_path = Column(String(256), nullable=True)
    summary_json = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def classify_congestion(density: float, speed: float) -> str:
    if density < 40 and speed >= 45:
        return "LOW"
    if density < 70 and speed >= 22:
        return "MEDIUM"
    return "HIGH"


def write_hdfs_record(record: Dict[str, Any], ts: Optional[datetime] = None) -> str:
    now = ts or datetime.now()
    part_dir = (
        HDFS_TRAFFIC
        / f"year={now.year}"
        / f"month={now.month:02d}"
        / f"day={now.day:02d}"
    )
    part_dir.mkdir(parents=True, exist_ok=True)
    part_file = part_dir / "part-00000.jsonl"
    with open(part_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return str(part_file.relative_to(HDFS_ROOT)).replace("\\", "/")


def store_sensor_reading(
    road_id: str,
    road_name: str,
    vehicle_count: int,
    avg_speed: float,
    road_density: float,
    weather: str = "clear",
    temperature: float = 24.0,
    humidity: int = 65,
    wind_speed: float = 12.0,
    also_hdfs: bool = True,
    custom_ts: Optional[datetime] = None,
) -> Dict[str, Any]:
    cong = classify_congestion(road_density, avg_speed)
    now_utc = custom_ts or datetime.now(timezone.utc)

    with SessionLocal() as db:
        row = SensorReading(
            road_id=road_id,
            road_name=road_name,
            vehicle_count=int(vehicle_count),
            avg_speed=round(float(avg_speed), 1),
            road_density=round(float(road_density), 1),
            weather=weather.lower(),
            temperature=round(float(temperature), 1),
            humidity=int(humidity),
            wind_speed=round(float(wind_speed), 1),
            congestion_level=cong,
            timestamp=now_utc,
        )
        db.add(row)
        db.commit()
        db.refresh(row)

    local_hour = now_utc.astimezone().hour if now_utc.tzinfo else now_utc.hour
    payload = {
        "id": row.id,
        "road_id": road_id,
        "road_name": road_name,
        "vehicle_count": int(vehicle_count),
        "avg_speed": round(float(avg_speed), 1),
        "road_density": round(float(road_density), 1),
        "weather": weather.lower(),
        "temperature": round(float(temperature), 1),
        "humidity": int(humidity),
        "wind_speed": round(float(wind_speed), 1),
        "congestion_level": cong,
        "hour": local_hour,
        "timestamp": now_utc.isoformat(),
    }

    if also_hdfs:
        write_hdfs_record(payload, ts=now_utc.astimezone() if now_utc.tzinfo else now_utc)

    return payload


def store_sensor_readings_batch(records: List[Dict[str, Any]], also_hdfs: bool = True) -> int:
    if not records:
        return 0
    now_utc = datetime.now(timezone.utc)
    now_local = datetime.now()
    db_rows = []
    hdfs_lines = []

    for rec in records:
        ts_utc = rec.get("timestamp_utc") or now_utc
        ts_local = ts_utc.astimezone() if ts_utc.tzinfo else ts_utc
        cong = classify_congestion(rec["road_density"], rec["avg_speed"])
        db_rows.append(
            SensorReading(
                road_id=rec["road_id"],
                road_name=rec["road_name"],
                vehicle_count=int(rec["vehicle_count"]),
                avg_speed=round(float(rec["avg_speed"]), 1),
                road_density=round(float(rec["road_density"]), 1),
                weather=rec.get("weather", "clear").lower(),
                temperature=round(float(rec.get("temperature", 24.0)), 1),
                humidity=int(rec.get("humidity", 65)),
                wind_speed=round(float(rec.get("wind_speed", 12.0)), 1),
                congestion_level=cong,
                timestamp=ts_utc,
            )
        )
        hdfs_lines.append(
            json.dumps(
                {
                    "road_id": rec["road_id"],
                    "road_name": rec["road_name"],
                    "vehicle_count": int(rec["vehicle_count"]),
                    "avg_speed": round(float(rec["avg_speed"]), 1),
                    "road_density": round(float(rec["road_density"]), 1),
                    "weather": rec.get("weather", "clear").lower(),
                    "congestion_level": cong,
                    "hour": ts_local.hour,
                    "timestamp": ts_utc.isoformat(),
                }
            )
        )

    with SessionLocal() as db:
        db.add_all(db_rows)
        db.commit()

    if also_hdfs and hdfs_lines:
        part_dir = (
            HDFS_TRAFFIC
            / f"year={now_local.year}"
            / f"month={now_local.month:02d}"
            / f"day={now_local.day:02d}"
        )
        part_dir.mkdir(parents=True, exist_ok=True)
        with open(part_dir / "part-00000.jsonl", "a", encoding="utf-8") as f:
            f.write("\n".join(hdfs_lines) + "\n")

    return len(db_rows)


def get_latest_by_road() -> Dict[str, Dict[str, Any]]:
    with SessionLocal() as db:
        subq = (
            db.query(
                SensorReading.road_id,
                func.max(SensorReading.id).label("max_id"),
            )
            .group_by(SensorReading.road_id)
            .subquery()
        )
        rows = (
            db.query(SensorReading)
            .join(subq, SensorReading.id == subq.c.max_id)
            .all()
        )
        result: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            result[r.road_id] = {
                "road_id": r.road_id,
                "road_name": r.road_name,
                "count": r.vehicle_count,
                "speed": r.avg_speed,
                "density": r.road_density,
                "weather": r.weather,
                "temperature": r.temperature,
                "humidity": r.humidity,
                "wind_speed": r.wind_speed,
                "congestion_level": r.congestion_level,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
            }
        return result


def get_recent_records(
    limit: int = 30,
    road_id: Optional[str] = None,
    congestion: Optional[str] = None,
) -> List[Dict[str, Any]]:
    with SessionLocal() as db:
        q = db.query(SensorReading)
        if road_id and road_id != "all":
            q = q.filter(SensorReading.road_id == road_id)
        if congestion and congestion != "all":
            q = q.filter(SensorReading.congestion_level == congestion.upper())
        rows = q.order_by(desc(SensorReading.id)).limit(limit).all()
        return [
            {
                "id": r.id,
                "road_id": r.road_id,
                "road_name": r.road_name,
                "vehicle_count": r.vehicle_count,
                "avg_speed": r.avg_speed,
                "road_density": r.road_density,
                "weather": r.weather,
                "temperature": r.temperature,
                "congestion_level": r.congestion_level,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
            }
            for r in rows
        ]


def get_road_timeseries(limit_per_road: int = 25) -> Dict[str, Any]:
    """Return ordered recent history per road so Dashboard charts initialize populated."""
    with SessionLocal() as db:
        rows = (
            db.query(SensorReading)
            .order_by(desc(SensorReading.id))
            .limit(limit_per_road * 8)
            .all()
        )
    by_road: Dict[str, List[Dict[str, Any]]] = {}
    for r in reversed(rows):
        by_road.setdefault(r.road_id, []).append(
            {
                "count": r.vehicle_count,
                "speed": r.avg_speed,
                "density": r.road_density,
                "ts": r.timestamp.strftime("%H:%M:%S") if r.timestamp else "",
            }
        )
    for k in by_road:
        by_road[k] = by_road[k][-limit_per_road:]
    return by_road


def get_hdfs_status() -> Dict[str, Any]:
    files: List[Dict[str, Any]] = []
    total_bytes = 0
    total_lines = 0

    for root, _, filenames in os.walk(HDFS_ROOT):
        for fn in filenames:
            fp = Path(root) / fn
            size = fp.stat().st_size
            total_bytes += size
            lines = 0
            if fp.suffix == ".jsonl":
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    lines = sum(1 for _ in f)
                total_lines += lines
            files.append(
                {
                    "path": "/" + str(fp.relative_to(HDFS_ROOT)).replace("\\", "/"),
                    "size_kb": round(size / 1024, 2),
                    "records": lines,
                    "modified": datetime.fromtimestamp(fp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

    with SessionLocal() as db:
        db_records = db.query(func.count(SensorReading.id)).scalar() or 0
        pred_records = db.query(func.count(PredictionLog.id)).scalar() or 0

    files.sort(key=lambda x: x["path"], reverse=True)
    return {
        "db_records": db_records,
        "hdfs_records": total_lines,
        "prediction_logs": pred_records,
        "total_size_kb": round(total_bytes / 1024, 2),
        "partition_count": len(files),
        "partitions": files[:15],
    }


def preview_hdfs_file(rel_path: str, limit: int = 12) -> Dict[str, Any]:
    clean = rel_path.lstrip("/").replace("..", "")
    fp = (HDFS_ROOT / clean).resolve()
    if not str(fp).startswith(str(HDFS_ROOT.resolve())) or not fp.exists():
        return {"path": rel_path, "lines": [], "error": "Partition not found"}
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        all_lines = f.read().splitlines()
    tail = all_lines[-limit:] if len(all_lines) > limit else all_lines
    return {"path": "/" + clean.replace("\\", "/"), "total_lines": len(all_lines), "lines": tail}


def add_alert(level: str, title: str, message: str, road_id: Optional[str] = None) -> Dict[str, Any]:
    with SessionLocal() as db:
        alert = TrafficAlert(
            level=level,
            road_id=road_id,
            title=title,
            message=message,
            active=1,
        )
        db.add(alert)
        db.commit()
        db.refresh(alert)
        return {
            "id": alert.id,
            "level": alert.level,
            "road_id": alert.road_id,
            "title": alert.title,
            "message": alert.message,
            "timestamp": alert.timestamp.isoformat(),
        }


def get_active_alerts(limit: int = 8) -> List[Dict[str, Any]]:
    with SessionLocal() as db:
        rows = (
            db.query(TrafficAlert)
            .filter(TrafficAlert.active == 1)
            .order_by(desc(TrafficAlert.id))
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "level": r.level,
                "road_id": r.road_id,
                "title": r.title,
                "message": r.message,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
            }
            for r in rows
        ]


def dismiss_alert_db(alert_id: int) -> bool:
    with SessionLocal() as db:
        row = db.query(TrafficAlert).filter(TrafficAlert.id == alert_id).first()
        if not row:
            return False
        row.active = 0
        db.commit()
        return True


def clear_alerts_db() -> int:
    with SessionLocal() as db:
        count = db.query(TrafficAlert).filter(TrafficAlert.active == 1).update({"active": 0})
        db.commit()
        return count


def log_prediction(
    model_name: str,
    vehicle_count: int,
    avg_speed: float,
    road_density: float,
    time_of_day: str,
    weather: str,
    predicted_level: str,
    congestion_score: int,
    confidence: float,
) -> None:
    with SessionLocal() as db:
        row = PredictionLog(
            model_name=model_name,
            vehicle_count=vehicle_count,
            avg_speed=avg_speed,
            road_density=road_density,
            time_of_day=time_of_day,
            weather=weather,
            predicted_level=predicted_level,
            congestion_score=congestion_score,
            confidence=confidence,
        )
        db.add(row)
        db.commit()


def get_prediction_history(limit: int = 12) -> List[Dict[str, Any]]:
    with SessionLocal() as db:
        rows = db.query(PredictionLog).order_by(desc(PredictionLog.id)).limit(limit).all()
        return [
            {
                "id": r.id,
                "model_name": r.model_name.upper(),
                "vehicle_count": r.vehicle_count,
                "avg_speed": r.avg_speed,
                "road_density": r.road_density,
                "time_of_day": r.time_of_day,
                "weather": r.weather,
                "predicted_level": r.predicted_level,
                "congestion_score": r.congestion_score,
                "confidence": r.confidence,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
            }
            for r in rows
        ]
