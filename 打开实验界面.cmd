@echo off
setlocal
cd /d "%~dp0"
if exist ".runtime\venv\Scripts\pythonw.exe" (
    start "" ".runtime\venv\Scripts\pythonw.exe" "desktop.py"
    exit /b
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "desktop.py"
    exit /b
)
python desktop.py
if errorlevel 1 pause
