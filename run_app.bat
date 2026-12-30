@echo off
REM Starts the web app using the environment made by setup_windows.bat
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m streamlit run app\app.py
pause
