@echo off
setlocal
cd /d "%~dp0"
python -B ice_control.py start --open
if errorlevel 1 (
  pause
  exit /b 1
)
