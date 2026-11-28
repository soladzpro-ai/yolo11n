@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Reinstall Python 3.11

where winget >nul 2>&1
if errorlevel 1 (
    echo [ERROR] winget was not found. Install App Installer from Microsoft Store first.
    pause
    exit /b 1
)

echo.
echo This script finds installed Python versions other than 3.11.
echo It will ask for confirmation before uninstalling them.
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
    "$paths = @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*');" ^
    "$apps = Get-ItemProperty -Path $paths -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -like 'Python 3.*' };" ^
    "$targets = @($apps | Where-Object { $_.DisplayName -notlike 'Python 3.11*' -and $_.DisplayName -notlike '*Executables*' -and $_.DisplayName -notlike '*Test Suite*' -and $_.DisplayName -notlike '*Documentation*' -and $_.DisplayName -notlike '*Add to Path*' -and $_.DisplayName -notlike '*Core Interpreter*' -and $_.DisplayName -notlike '*Tcl/Tk Support*' -and $_.DisplayName -notlike '*Standard Library*' -and $_.DisplayName -notlike '*Development Libraries*' -and $_.DisplayName -notlike '*pip Bootstrap*' } | Select-Object -ExpandProperty DisplayName -Unique);" ^
    "if ($targets.Count -eq 0) { Write-Host '[OK] No other Python version found.' } else { Write-Host 'Other Python versions found:'; $targets | ForEach-Object { Write-Host (' - ' + $_) }; $answer = Read-Host 'Uninstall these versions? Type Y'; if ($answer.ToUpperInvariant() -ne 'Y') { Write-Host 'Cancelled.'; exit 2 }; foreach ($name in $targets) { Write-Host ('Uninstalling ' + $name); & winget.exe uninstall --name $name --exact --silent --accept-source-agreements; if ($LASTEXITCODE -ne 0) { Write-Warning ('Could not uninstall ' + $name) } } }"

if errorlevel 2 (
    echo Cancelled. No Python version was uninstalled.
    pause
    exit /b 2
)

echo.
echo Installing Python 3.11...
winget install --id Python.Python.3.11 --exact --scope user --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
    echo [ERROR] Python 3.11 installation failed.
    pause
    exit /b 1
)

echo.
py -3.11 --version
echo Python 3.11 is ready. You can now run the setup commands in README.md.
pause
