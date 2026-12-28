@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================
echo   STS-01 All-In-One Workspace Setup
echo ============================================
echo.

set "NO_PAUSE=0"
set "IS_HELP=0"
set "RECREATE_VENV=0"

for %%A in (%*) do (
    if /I "%%~A"=="--no-pause" set "NO_PAUSE=1"
    if /I "%%~A"=="--help" set "IS_HELP=1"
    if /I "%%~A"=="-h" set "IS_HELP=1"
    if /I "%%~A"=="--recreate-venv" set "RECREATE_VENV=1"
)

set "PY_CMD="

if "%RECREATE_VENV%"=="0" if exist ".venv\Scripts\python.exe" (
    call :try_python ".venv\Scripts\python.exe"
)

if not defined PY_CMD call :try_python py -3
if not defined PY_CMD call :try_python python
if not defined PY_CMD call :try_python python3
if not defined PY_CMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_CMD call :try_python "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PY_CMD call :try_python "C:\Python312\python.exe"
if not defined PY_CMD call :try_python "C:\Python311\python.exe"
if not defined PY_CMD call :try_python "C:\Python310\python.exe"

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ was not found on this machine.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo or run: winget install Python.Python.3.11
    if "%NO_PAUSE%"=="0" if "%IS_HELP%"=="0" pause
    exit /b 1
)

echo [*] Using Python: %PY_CMD%
echo.

%PY_CMD% setup_workspace.py %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] STS-01 setup exited with code %EXIT_CODE%.
    if "%NO_PAUSE%"=="0" if "%IS_HELP%"=="0" pause
    exit /b %EXIT_CODE%
)

if "%NO_PAUSE%"=="0" if "%IS_HELP%"=="0" (
    echo.
    pause
)
exit /b 0

:try_python
if "%~2"=="" (
    if not "%~1"=="python" if not "%~1"=="python3" if not exist "%~1" exit /b 1
    "%~1" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set PY_CMD="%~1"
) else (
    %1 %2 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=%1 %2"
)
exit /b 0
