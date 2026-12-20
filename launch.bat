@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\pythonw.exe".
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m file_cleaner.cli app
exit /b 0
