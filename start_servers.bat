@echo off
title CNC Handwriting Studio Launcher
cd /d "%~dp0"
echo ===================================================
echo   Launching CNC Handwriting Studio Servers
echo ===================================================
echo.

echo [1/2] Starting Backend Server (Port 8000)...
start "CNC Backend API (Port 8000)" cmd /k "cd /d "%~dp0" && backend\venv\Scripts\python.exe -m uvicorn --app-dir backend app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend\app"

timeout /t 2 >nul

echo [2/2] Starting Frontend UI Server (Port 3000)...
start "CNC Frontend UI (Port 3000)" cmd /k "cd /d "%~dp0" && python -m http.server 3000 --directory frontend"

echo.
echo ===================================================
echo All servers launched in separate windows!
echo.
echo   Frontend UI:       http://localhost:3000
echo   Backend API:       http://localhost:8000
echo   API Documentation: http://localhost:8000/docs
echo ===================================================
echo.
pause

