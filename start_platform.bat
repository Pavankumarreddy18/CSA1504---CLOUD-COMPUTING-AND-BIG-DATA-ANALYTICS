@echo off
title TrafficIQ v3.5 - Cloud and AI Traffic Platform
cd /d "%~dp0"
echo ===================================================
echo   Starting TrafficIQ v3.5 (FastAPI + ML + Hadoop)
echo ===================================================
echo.
python run_server.py
pause
