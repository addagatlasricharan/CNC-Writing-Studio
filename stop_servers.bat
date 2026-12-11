@echo off
title Stop CNC Handwriting Studio Servers
cd /d "%~dp0"
echo Stopping servers on port 8000 and 3000...

for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo Terminating Backend PID: %%a
    taskkill /f /pid %%a >nul 2>&1
)

for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":3000" ^| findstr "LISTENING"') do (
    echo Terminating Frontend PID: %%a
    taskkill /f /pid %%a >nul 2>&1
)

echo.
echo All servers on ports 8000 and 3000 have been stopped.
pause

