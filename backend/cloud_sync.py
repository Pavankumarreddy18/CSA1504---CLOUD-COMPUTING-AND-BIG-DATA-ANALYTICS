"""
Cloud Database Replication Adapter (Update #2):
Supports real-time replication of live sensor telemetry & alerts to:
- Firebase Realtime Database (via REST API, no extra SDK required)
Configured via .env (FIREBASE_DB_URL) or runtime /api/cloud/config endpoint.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Optional

import requests

CLOUD_STATE: Dict[str, Any] = {
    "firebase_url": os.getenv("FIREBASE_DB_URL", "").strip().rstrip("/"),
    "tomtom_api_key": os.getenv("TOMTOM_API_KEY", "").strip(),
    "data_mode": os.getenv("TRAFFIC_DATA_MODE", "uci_replay"),  # physics | uci_replay | tomtom
    "synced_batches": 0,
    "last_sync_at": None,
    "last_error": None,
}


def update_cloud_config(
    firebase_url: Optional[str] = None,
    tomtom_api_key: Optional[str] = None,
    data_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if firebase_url is not None:
        CLOUD_STATE["firebase_url"] = firebase_url.strip().rstrip("/")
        CLOUD_STATE["last_error"] = None
    if tomtom_api_key is not None:
        CLOUD_STATE["tomtom_api_key"] = tomtom_api_key.strip()
    if data_mode is not None and data_mode in ("physics", "uci_replay", "tomtom"):
        CLOUD_STATE["data_mode"] = data_mode
    return get_cloud_status()


def sync_to_firebase(sensors: Dict[str, Any], weather: Dict[str, Any]) -> bool:
    url = CLOUD_STATE["firebase_url"]
    if not url:
        return False
    try:
        payload = {
            "updated_at": datetime.now().isoformat(),
            "weather": weather,
            "corridors": sensors,
        }
        r = requests.put(f"{url}/trafficiq/latest.json", json=payload, timeout=3.5)
        if r.status_code in (200, 201):
            CLOUD_STATE["synced_batches"] += 1
            CLOUD_STATE["last_sync_at"] = datetime.now().strftime("%H:%M:%S")
            CLOUD_STATE["last_error"] = None
            return True
        CLOUD_STATE["last_error"] = f"HTTP {r.status_code}"
        return False
    except Exception as e:
        CLOUD_STATE["last_error"] = str(e)[:80]
        return False


def get_cloud_status() -> Dict[str, Any]:
    return {
        "firebase_connected": bool(CLOUD_STATE["firebase_url"]),
        "firebase_url_masked": (
            CLOUD_STATE["firebase_url"][:32] + "…"
            if len(CLOUD_STATE["firebase_url"]) > 32
            else CLOUD_STATE["firebase_url"]
        ),
        "tomtom_configured": bool(CLOUD_STATE["tomtom_api_key"]),
        "data_mode": CLOUD_STATE["data_mode"],
        "synced_batches": CLOUD_STATE["synced_batches"],
        "last_sync_at": CLOUD_STATE["last_sync_at"],
        "last_error": CLOUD_STATE["last_error"],
    }
