@echo off
REM Opens Jupyter for the notebook using the same environment
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m jupyter notebook notebooks\exoplanet_hunter.ipynb
pause
