@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the project environment first using README.md.
  pause
  exit /b 1
)
powershell -NoProfile -Command "try { if ((Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8501/_stcore/health' -TimeoutSec 2).StatusCode -eq 200) { exit 0 } } catch {} exit 1"
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b 0
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless=false --browser.serverAddress=127.0.0.1
if errorlevel 1 pause
