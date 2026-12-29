@echo off
cd /d "%~dp0"
set "PY=python"
if defined AI_LAB_PYTHON set "PY=%AI_LAB_PYTHON%"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" app.py --open
pause
