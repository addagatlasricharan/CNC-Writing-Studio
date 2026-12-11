@echo off
title CNC Frontend UI (Port 3000)
cd /d "%~dp0"
echo Starting CNC Frontend UI on http://localhost:3000 ...
python -m http.server 3000 --directory frontend
pause

