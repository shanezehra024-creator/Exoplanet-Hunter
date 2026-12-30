@echo off
REM One-time setup on Windows: creates a private Python environment and installs the libraries.
cd /d "%~dp0"
py -3.13 -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe py -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe python -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe (
  echo.
  echo ERROR: Python was not found. Install Python 3.13 from https://www.python.org/downloads/
  echo and TICK "Add python.exe to PATH" on the first installer screen. Then run this file again.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Setup finished. Now double-click run_app.bat
pause
