# TrafficIQ v3.0 – Cloud-Based Intelligent Traffic Prediction & Big Data Analytics Platform

Full-stack intelligent traffic platform combining IoT telemetry ingestion, date-partitioned HDFS storage, Python MapReduce aggregation, scikit-learn & XGBoost traffic congestion prediction, and multi-hop Dijkstra / A* route recommendation.

## Modules
1. **Module 1 – Traffic Data Collection & Cloud Storage**: Live road & weather sensors, SQLAlchemy persistence, date-partitioned HDFS `.jsonl` files, batch CSV dataset upload, and CSV export.
2. **Module 2 – AI-Based Traffic Prediction**: Trained Random Forest, XGBoost, and Temporal Neural models predicting `LOW` / `MEDIUM` / `HIGH` congestion with probability breakdowns, feature importance, and 24-hour forecasts.
3. **Module 3 – Autonomous Route Recommendation**: Congestion-weighted **Dijkstra's** & **A\*** search across a 15-junction Bangalore road network rendered on OpenStreetMap via Leaflet.

## Quick Start
```bash
pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Or double-click `start_platform.bat` on Windows, then open `http://127.0.0.1:8000`.

## Auto-Sync to GitHub
Run `start_autosync.bat` (or `python auto_sync.py`) to watch for file changes and automatically commit & push updates to GitHub.
