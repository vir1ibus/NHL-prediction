@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="full" (
  python -B ice_control.py train --profile full
) else (
  python -B ice_control.py train --profile limited
)
if errorlevel 1 (
  pause
  exit /b 1
)
