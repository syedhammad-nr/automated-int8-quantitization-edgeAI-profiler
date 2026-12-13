@echo off
REM EdgeQuant Studio - one-time setup on Windows (creates .venv and installs dependencies).
REM Usage:  scripts\setup_windows.bat          runtime dependencies only
REM         scripts\setup_windows.bat --dev    also installs pytest (needed to run the tests)
REM Requires Python 3.11+ on PATH (python.org installer or the "py" launcher). Internet is needed ONLY here.
setlocal
cd /d "%~dp0\.."

set PYCMD=
where py >nul 2>nul && set PYCMD=py -3
if "%PYCMD%"=="" (where python >nul 2>nul && set PYCMD=python)
if "%PYCMD%"=="" (
  echo [EdgeQuant] Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/
  echo             ^(tick "Add python.exe to PATH" in the installer^) and run this script again.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [EdgeQuant] Creating virtual environment in .venv ...
  %PYCMD% -m venv .venv || exit /b 1
)
echo [EdgeQuant] Installing dependencies ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

set REQ=requirements.txt
if /I "%~1"=="--dev" set REQ=requirements-dev.txt
".venv\Scripts\python.exe" -m pip install -r %REQ%
if errorlevel 1 (
  echo.
  echo [EdgeQuant] The pinned versions could not be installed ^(different Python version?^). Trying flexible versions ...
  ".venv\Scripts\python.exe" -m pip install -r requirements-flexible.txt || exit /b 1
  if /I "%~1"=="--dev" ".venv\Scripts\python.exe" -m pip install pytest || exit /b 1
  echo [EdgeQuant] NOTE: flexible versions are unverified - run scripts\run_tests.bat to check.
)
echo.
echo [EdgeQuant] Setup complete.
echo   Start the app :  scripts\run_windows.bat
echo   Run the tests :  scripts\run_tests.bat   ^(needs: scripts\setup_windows.bat --dev^)
endlocal
