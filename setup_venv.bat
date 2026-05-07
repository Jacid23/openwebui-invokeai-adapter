@echo off
REM ===========================================================
REM   One-time venv setup for the OpenWebUI -> InvokeAI adapter
REM ===========================================================
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: 'python' is not on PATH.
  echo Install Python 3.10+ from https://www.python.org/ and try again.
  pause
  exit /b 1
)

if exist ".venv" (
  echo .venv already exists — reusing it.
) else (
  echo Creating virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo ERROR: Failed to create venv.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo ERROR: Failed to activate venv.
  pause
  exit /b 1
)

echo.
echo Upgrading pip ...
python -m pip install --upgrade pip
if errorlevel 1 (
  echo ERROR: pip upgrade failed.
  pause
  exit /b 1
)

echo.
echo Installing requirements ...
pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: requirements install failed.
  pause
  exit /b 1
)

echo.
echo ===========================================================
echo   Setup complete. Run "run_adapter.bat" to start.
echo ===========================================================
pause
