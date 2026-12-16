@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="auto" (
  python -B ice_control.py worker
) else (
  python -B ice_control.py update
)
if errorlevel 1 (
  pause
  exit /b 1
)
