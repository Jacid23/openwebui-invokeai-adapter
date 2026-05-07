@echo off
REM ===========================================================
REM   Start the OpenWebUI -> InvokeAI adapter
REM ===========================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo ERROR: venv not found. Run setup_venv.bat first.
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
python openwebui_adapter.py
pause
