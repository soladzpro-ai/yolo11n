@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Install YOLO11n OpenVINO Iris Xe viewer
cd /d "%~dp0"

set "ROOT_MODEL=%~dp0..\yolo11n.pt"

if not exist "%ROOT_MODEL%" (
    echo [ERROR] Root model was not found:
    echo %ROOT_MODEL%
    echo Keep yolo11n.pt in the project root first.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the independent Python 3.11 environment...
    where py >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python Launcher was not found. Install Python 3.11 first.
        pause
        exit /b 1
    )
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create the OpenVINO environment.
        pause
        exit /b 1
    )
)

echo Installing the independent OpenVINO dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :install_failed
".venv\Scripts\python.exe" -m pip install -r requirements-openvino.txt
if errorlevel 1 goto :install_failed

echo Copying the model into this independent folder...
copy /Y "%ROOT_MODEL%" ".\yolo11n.pt" >nul
if errorlevel 1 goto :install_failed

echo Exporting YOLO11n to OpenVINO...
".venv\Scripts\python.exe" prepare_openvino.py
if errorlevel 1 goto :install_failed

echo.
echo [OK] OpenVINO viewer is ready.
echo Run run-openvino.ps1 to start it.
pause
exit /b 0

:install_failed
echo [ERROR] OpenVINO setup failed.
pause
exit /b 1
