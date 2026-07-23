@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment was not found.
    echo Please run these commands once:
    echo python -m venv .venv
    echo .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Opening the web app...
start "" "http://localhost:8501"

".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501

pause
