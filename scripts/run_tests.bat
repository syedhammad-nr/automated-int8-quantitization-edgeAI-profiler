@echo off
REM EdgeQuant Studio - run the automated test-suite (no internet, no paid services).
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
  echo [EdgeQuant] Virtual environment not found. Run scripts\setup_windows.bat --dev first.
  exit /b 1
)
".venv\Scripts\python.exe" -m pytest tests %*
endlocal
