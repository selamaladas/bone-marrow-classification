@echo off
setlocal

cd /d "%~dp0"

if not exist "app.py" (
    echo app.py was not found in this folder.
    echo Put this file inside the main project folder, next to app.py.
    pause
    exit /b 1
)

if not exist "requirements.txt" (
    echo requirements.txt was not found in this folder.
    echo Put this file inside the main project folder, next to requirements.txt.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Python is not installed or not available in PATH.
        echo Install Python 3.10 or 3.11, then run this file again.
        pause
        exit /b 1
    )
)

echo Installing requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install requirements.
    pause
    exit /b 1
)

echo Opening the web app...
start "" "http://localhost:8501"

".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501

pause
