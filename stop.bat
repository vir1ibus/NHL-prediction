@echo off
setlocal
cd /d "%~dp0"
python -B ice_control.py stop
if errorlevel 1 (
  pause
  exit /b 1
)
