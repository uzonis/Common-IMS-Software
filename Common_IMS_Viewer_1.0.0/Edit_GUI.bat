@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title Pygubu Designer - Common IMS Viewer 1.0.0
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_environment.ps1"
set "APP_RC=%ERRORLEVEL%"
if not "%APP_RC%"=="0" goto :done
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
"%~dp0.venv\Scripts\python.exe" -B -E -s -m pygubudesigner "%~dp0ui\viewer.ui" %*
set "APP_RC=%ERRORLEVEL%"
:done
if not "%APP_RC%"=="0" (
    echo Viewer launcher exited with code %APP_RC%.
    if not defined IMS_VIEWER_NO_PAUSE pause
)
exit /b %APP_RC%
