"""
Smart launcher for TrafficIQ v3.5.
- Checks if TrafficIQ is already running on port 8000..8020; if so, opens browser to it.
- Otherwise finds the first free port starting from 8000, launches Uvicorn,
  waits until /api/health responds, and opens the browser automatically.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import webbrowser

import requests
import uvicorn


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) != 0


def _is_trafficiq_running(host: str, port: int) -> bool:
    try:
        r = requests.get(f"http://{host}:{port}/api/health", timeout=0.8)
        if r.status_code == 200 and r.json().get("ml_ready") is not None:
            return True
    except Exception:
        pass
    return False


def _open_when_ready(host: str, port: int) -> None:
    url = f"http://{host}:{port}"
    for _ in range(40):
        if _is_trafficiq_running(host, port):
            print(f"\n[TrafficIQ] Server ready at {url} — opening browser...\n")
            webbrowser.open(url)
            return
        time.sleep(0.4)


def main() -> None:
    host = "127.0.0.1"

    # Reuse if TrafficIQ is already running on 8000..8010
    for p in range(8000, 8011):
        if not _is_port_free(host, p) and _is_trafficiq_running(host, p):
            url = f"http://{host}:{p}"
            print(f"[TrafficIQ] Already running at {url} — opening browser...")
            webbrowser.open(url)
            return

    # Otherwise pick first free port from 8000..8050
    chosen_port = None
    for p in range(8000, 8051):
        if _is_port_free(host, p):
            chosen_port = p
            break

    if chosen_port is None:
        print("Error: No free port found between 8000 and 8050.")
        sys.exit(1)

    if chosen_port != 8000:
        print(f"[TrafficIQ] Port 8000 is busy; using free port {chosen_port} instead.")

    threading.Thread(target=_open_when_ready, args=(host, chosen_port), daemon=True).start()
    uvicorn.run("backend.app:app", host=host, port=chosen_port, log_level="info")


if __name__ == "__main__":
    main()
