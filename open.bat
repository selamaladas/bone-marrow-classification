@echo off
setlocal

cd /d "%~dp0"
set "PORT=8502"

if not exist "app.py" (
    if exist "FINAL_SUBMISSION\app.py" (
        cd /d "%~dp0FINAL_SUBMISSION"
    ) else (
        echo app.py was not found.
        echo Put this file in the main project folder next to app.py.
        pause
        exit /b 1
    )
)

if not exist "requirements.txt" (
    echo requirements.txt was not found.
    echo Put this file in the main project folder next to requirements.txt.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Python is not installed or not added to PATH.
        echo Install Python 3.10 or 3.11, then run this file again.
        pause
        exit /b 1
    )
)

echo Installing requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Requirements installation failed.
    pause
    exit /b 1
)

echo Starting app on port %PORT%...
start "Streamlit App" /D "%cd%" cmd /k ".venv\Scripts\python.exe -m streamlit run app.py --server.port %PORT% --server.address localhost"

echo Waiting for the app to start...
timeout /t 8 /nobreak >nul

echo Opening app...
start "" "http://localhost:%PORT%"

pause
