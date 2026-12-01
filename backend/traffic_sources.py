"""
Real Traffic Data Sources Manager (Update #1):
1. TomTom Live Traffic Flow API adapter (for real Bengaluru road speeds when TOMTOM_API_KEY is set)
2. Real 48,204-row UCI Metro Interstate Traffic Volume Dataset loader & sequential stream replayer
3. Open-Meteo Live Bengaluru Weather + Greenshields Physics fallback
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
UCI_CSV_PATH = BASE_DIR / "data" / "uci_metro_traffic.csv"

# Real coordinates along each of the 6 monitored Bengaluru corridors for TomTom Flow API
CORRIDOR_COORDS: Dict[str, Dict[str, Any]] = {
    "nh48": {"name": "NH-48 Tumkur Rd", "lat": 13.0285, "lng": 77.5409, "cap": 2400},
    "nh44": {"name": "NH-44 Bellary Rd", "lat": 13.0620, "lng": 77.5936, "cap": 2500},
    "mg": {"name": "MG Road", "lat": 12.9756, "lng": 77.6066, "cap": 2200},
    "omr": {"name": "Old Madras Rd", "lat": 12.9935, "lng": 77.6611, "cap": 2300},
    "hosur": {"name": "Hosur Elevated Rd", "lat": 12.8914, "lng": 77.6410, "cap": 2600},
    "orr": {"name": "Outer Ring Road", "lat": 12.9367, "lng": 77.6908, "cap": 3000},
}

_UCI_DF: Optional[pd.DataFrame] = None
_UCI_CURSOR: int = 0


def _map_uci_weather(w_main: str) -> str:
    w = str(w_main).strip().lower()
    if w in ("clear",):
        return "Clear"
    if w in ("clouds", "mist", "haze"):
        return "Cloudy"
    if w in ("fog", "smoke"):
        return "Fog"
    if w in ("thunderstorm", "squall"):
        return "Storm"
    return "Rain"


def load_uci_dataframe() -> Optional[pd.DataFrame]:
    global _UCI_DF
    if _UCI_DF is not None:
        return _UCI_DF
    if not UCI_CSV_PATH.exists():
        return None
    df = pd.read_csv(UCI_CSV_PATH)
    df["dt"] = pd.to_datetime(df["date_time"], errors="coerce")
    df = df.dropna(subset=["dt", "traffic_volume"]).reset_index(drop=True)
    _UCI_DF = df
    return _UCI_DF


def prepare_uci_training_df(max_rows: int = 15000) -> Optional[pd.DataFrame]:
    """Transform real UCI Metro Interstate Traffic Volume rows into ML training format."""
    df = load_uci_dataframe()
    if df is None or df.empty:
        return None

    if len(df) > max_rows:
        df = df.iloc[-max_rows:].reset_index(drop=True)

    vol = df["traffic_volume"].astype(float).clip(100, 7200)
    # Normalize 0..7200 veh/hr to road density 5..98% and Greenshields speed
    density = np.clip((vol / 7200.0) * 95.0, 5.0, 98.0)
    weather_str = df["weather_main"].apply(_map_uci_weather)
    w_code_map = {"Clear": 0, "Cloudy": 1, "Rain": 2, "Fog": 3, "Storm": 4}
    weather_code = weather_str.map(w_code_map).fillna(0).astype(int)
    w_pen = np.array([0.0, 0.04, 0.14, 0.18, 0.25])[weather_code]

    speed = np.clip(92.0 * (1.0 - (density / 106.0)) * (1.0 - w_pen * 0.45), 8.0, 105.0)
    veh_count = np.clip((vol * 0.42).round(), 100, 3000).astype(int)
    hours = df["dt"].dt.hour.astype(int)

    # Prior hour congestion lag from real sequence
    target = np.where(density < 40, 0, np.where(density < 68, 1, 2))
    prev_cong = np.roll(target, 1)
    prev_cong[0] = target[0]

    return pd.DataFrame(
        {
            "vehicle_count": veh_count,
            "avg_speed": np.round(speed, 1),
            "road_density": np.round(density, 1),
            "hour": hours,
            "weather_code": weather_code,
            "prev_congestion": prev_cong,
            "congestion_label": target,
        }
    )


def get_next_uci_tick() -> Optional[Dict[str, Dict[str, Any]]]:
    """Stream next 6 sequential real UCI readings mapped onto the 6 corridors."""
    global _UCI_CURSOR
    df = load_uci_dataframe()
    if df is None or df.empty:
        return None

    out: Dict[str, Dict[str, Any]] = {}
    # Offset each corridor slightly in the historical sequence for realistic cross-road spread
    offsets = {"nh48": 0, "nh44": 3, "mg": 7, "omr": 11, "hosur": 15, "orr": 18}
    n = len(df)
    for rid, cfg in CORRIDOR_COORDS.items():
        row = df.iloc[(_UCI_CURSOR + offsets[rid]) % n]
        raw_vol = float(row["traffic_volume"])
        # Scale corridor density slightly by road profile while keeping real UCI curve
        scale = 0.72 if rid in ("nh48", "nh44") else (0.95 if rid in ("mg", "omr") else 1.15)
        density = round(min(97.0, max(8.0, (raw_vol / 6800.0) * 90.0 * scale)), 1)
        w_cond = _map_uci_weather(row["weather_main"])
        w_mult = {"Clear": 1.0, "Cloudy": 0.96, "Rain": 0.82, "Fog": 0.75, "Storm": 0.68}[w_cond]
        speed = round(max(8.0, min(92.0, 82.0 * (1.0 - density / 106.0) * w_mult)), 1)
        veh_count = int(max(140, min(3000, raw_vol * 0.42 * scale)))
        temp_c = round(float(row["temp"]) - 273.15, 1) if pd.notna(row["temp"]) and float(row["temp"]) > 150 else 23.0

        out[rid] = {
            "road_id": rid,
            "road_name": cfg["name"],
            "vehicle_count": veh_count,
            "avg_speed": speed,
            "road_density": density,
            "weather": w_cond,
            "temperature": temp_c,
            "humidity": min(98, max(35, int(row["clouds_all"]) if pd.notna(row["clouds_all"]) else 65)),
            "wind_speed": 11.5,
            "source_dt": str(row["date_time"]),
        }

    _UCI_CURSOR = (_UCI_CURSOR + 1) % n
    return out


def fetch_tomtom_corridors(api_key: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """Fetch live speed & congestion from TomTom Traffic Flow API for Bengaluru corridors."""
    if not api_key:
        return None
    out: Dict[str, Dict[str, Any]] = {}
    for rid, cfg in CORRIDOR_COORDS.items():
        url = (
            "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
            f"?point={cfg['lat']},{cfg['lng']}&key={api_key}"
        )
        try:
            r = requests.get(url, timeout=4.0)
            if r.status_code != 200:
                continue
            seg = r.json().get("flowSegmentData", {})
            cur_spd = float(seg.get("currentSpeed", 40.0))
            free_spd = max(cur_spd, float(seg.get("freeFlowSpeed", 60.0)))
            density = round(min(97.0, max(10.0, (1.0 - (cur_spd / free_spd)) * 100.0)), 1)
            veh_count = int(max(200, min(3000, (density / 100.0) * cfg["cap"])))
            out[rid] = {
                "road_id": rid,
                "road_name": cfg["name"],
                "vehicle_count": veh_count,
                "avg_speed": round(cur_spd, 1),
                "road_density": density,
            }
        except Exception:
            continue
    return out if out else None
