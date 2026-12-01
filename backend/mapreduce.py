"""
Python Hadoop-style MapReduce Engine.
Executes real Map -> Shuffle/Sort -> Reduce phases over HDFS JSONL partition
files to produce road-level and congestion-level analytical aggregations.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from sqlalchemy import desc

from .storage import HDFS_AGG, HDFS_ROOT, HDFS_TRAFFIC, MapReduceJob, SessionLocal


def _mapper(jsonl_paths: List[Path]) -> List[Tuple[str, Dict[str, Any]]]:
    """Map phase: emit (road_id, record_metrics) pairs from HDFS partitions."""
    mapped: List[Tuple[str, Dict[str, Any]]] = []
    for fp in jsonl_paths:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = rec.get("road_id", "unknown")
                mapped.append(
                    (
                        key,
                        {
                            "road_name": rec.get("road_name", key),
                            "vehicle_count": float(rec.get("vehicle_count", 0)),
                            "avg_speed": float(rec.get("avg_speed", 0)),
                            "road_density": float(rec.get("road_density", 0)),
                            "congestion": rec.get("congestion_level", "MEDIUM"),
                            "hour": int(rec.get("hour", 12)),
                        },
                    )
                )
    return mapped


def _shuffle_and_sort(
    mapped: List[Tuple[str, Dict[str, Any]]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Shuffle & Sort phase: group values by sorted key."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for k, v in mapped:
        grouped[k].append(v)
    return dict(sorted(grouped.items(), key=lambda item: item[0]))


def _reducer(key: str, values: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Reduce phase: aggregate counts, mean speed, mean density, peak hour, and congestion counts."""
    n = len(values)
    total_vehicles = sum(v["vehicle_count"] for v in values)
    avg_vehicles = round(total_vehicles / n, 1)
    avg_speed = round(sum(v["avg_speed"] for v in values) / n, 1)
    avg_density = round(sum(v["road_density"] for v in values) / n, 1)
    max_density = round(max(v["road_density"] for v in values), 1)

    cong_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    hour_loads: Dict[int, List[float]] = defaultdict(list)
    for v in values:
        c = v["congestion"]
        if c in cong_counts:
            cong_counts[c] += 1
        hour_loads[v["hour"]].append(v["road_density"])

    peak_hour = max(
        hour_loads.items(),
        key=lambda item: sum(item[1]) / len(item[1]),
    )[0]

    return {
        "road_id": key,
        "road_name": values[-1]["road_name"],
        "records": n,
        "avg_vehicle_count": avg_vehicles,
        "avg_speed_kmh": avg_speed,
        "avg_density_pct": avg_density,
        "peak_density_pct": max_density,
        "peak_hour": f"{peak_hour:02d}:00",
        "congestion_breakdown": cong_counts,
    }


def run_mapreduce_job(task_name: str = "Traffic Aggregation & Congestion Summary") -> Dict[str, Any]:
    """Execute a complete Map -> Shuffle -> Reduce job on HDFS partitions."""
    t0 = time.perf_counter()
    jsonl_files = list(HDFS_TRAFFIC.rglob("*.jsonl"))

    mapped = _mapper(jsonl_files)
    shuffled = _shuffle_and_sort(mapped)
    reduced = [_reducer(k, vals) for k, vals in shuffled.items()]

    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    job_num = int(time.time() * 1000) % 10000000
    job_id = f"job_{job_num:07d}"

    out_file = HDFS_AGG / f"{job_id}_summary.json"
    output_payload = {
        "job_id": job_id,
        "task_name": task_name,
        "executed_at": datetime.now().isoformat(),
        "partitions_scanned": len(jsonl_files),
        "records_processed": len(mapped),
        "duration_ms": duration_ms,
        "results": reduced,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    rel_out = "/" + str(out_file.relative_to(HDFS_ROOT)).replace("\\", "/")
    node_name = f"DataNode-{(job_num % 4) + 1}"

    with SessionLocal() as db:
        job_row = MapReduceJob(
            job_id=job_id,
            task_name=task_name,
            records_processed=len(mapped),
            duration_ms=duration_ms,
            status="Done",
            node=node_name,
            output_path=rel_out,
            summary_json=json.dumps(reduced),
        )
        db.add(job_row)
        db.commit()

    output_payload["output_path"] = rel_out
    output_payload["node"] = node_name
    return output_payload


def list_mapreduce_jobs(limit: int = 8) -> List[Dict[str, Any]]:
    with SessionLocal() as db:
        rows = (
            db.query(MapReduceJob)
            .order_by(desc(MapReduceJob.id))
            .limit(limit)
            .all()
        )
        jobs = []
        for r in rows:
            jobs.append(
                {
                    "job_id": r.job_id,
                    "task_name": r.task_name,
                    "records_processed": r.records_processed,
                    "duration_ms": r.duration_ms,
                    "status": r.status,
                    "node": r.node,
                    "output_path": r.output_path,
                    "results": json.loads(r.summary_json) if r.summary_json else [],
                    "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                }
            )
        return jobs
