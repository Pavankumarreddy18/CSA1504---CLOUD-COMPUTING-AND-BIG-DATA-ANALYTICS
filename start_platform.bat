@echo off
title TrafficIQ v3.0 - Cloud & AI Traffic Platform
cd /d "%~dp0"
echo ===================================================
echo   Starting TrafficIQ v3.0 (FastAPI + ML + Hadoop)
echo ===================================================
echo.
start "" http://127.0.0.1:8000
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
pause
