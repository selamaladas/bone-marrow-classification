@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment was not found.
    echo Please run setup first, or use OPEN_WEB.bat on this computer.
    pause
    exit /b 1
)

echo.
echo Keep this window open while your friend is using the web app.
echo.
echo Send your friend the URL that starts with Network URL.
echo If Windows Firewall asks, choose Allow access.
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501

pause
