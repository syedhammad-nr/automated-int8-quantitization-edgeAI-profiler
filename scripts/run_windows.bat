@echo off
REM EdgeQuant Studio - launch the app on http://localhost:8501 (local only).
REM Usage:  scripts\run_windows.bat            opens your browser
REM         scripts\run_windows.bat --no-browser
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
  echo [EdgeQuant] Virtual environment not found. Run scripts\setup_windows.bat first.
  exit /b 1
)

set HEADLESS=false
if /I "%~1"=="--no-browser" set HEADLESS=true

REM No telemetry, no external services. Everything stays on this machine.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.address localhost --server.headless %HEADLESS% --browser.gatherUsageStats false
endlocal
