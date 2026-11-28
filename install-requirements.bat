@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Install YOLO11n requirements
cd /d "%~dp0"

if not exist "requirements.txt" (
    echo [ERROR] requirements.txt was not found in:
    echo %CD%
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo .venv was not found. Creating it with Python 3.11...
    where py >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python Launcher was not found.
        echo Run reinstall-python311.bat first.
        pause
        exit /b 1
    )
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create a Python 3.11 virtual environment.
        echo Run reinstall-python311.bat first.
        pause
        exit /b 1
    )
)

echo.
echo Upgrading pip in the project .venv...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    pause
    exit /b 1
)

echo.
echo Installing packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed.
    pause
    exit /b 1
)

echo.
echo Checking installed dependencies...
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 (
    echo [ERROR] pip check found a dependency problem.
    pause
    exit /b 1
)

echo.
echo [OK] All requirements are installed in .venv.
echo You can now run run-yolo.ps1.
pause
