@echo off
title CNC Backend API (Port 8000)
cd /d "%~dp0"
echo Starting CNC Backend API Server on http://localhost:8000 ...
backend\venv\Scripts\python.exe -m uvicorn --app-dir backend app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend\app
pause

