@echo off
title TrafficIQ - GitHub Auto-Sync Watcher
cd /d "%~dp0"
echo ===================================================
echo   TrafficIQ GitHub Auto-Sync Watcher
echo   Automatically commits and pushes file changes
echo ===================================================
echo.
python auto_sync.py
pause
