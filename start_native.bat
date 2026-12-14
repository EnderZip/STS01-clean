@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\activate.bat".
    echo Please create the virtual environment first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python main.py --native %*
if errorlevel 1 (
    echo.
    echo [ERROR] STS-01 Native exited with code %errorlevel%.
    pause
    exit /b %errorlevel%
)
