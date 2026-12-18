@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title Common IMS Converter v1.0.1
if exist "%~dp0UserConfig.bat" call "%~dp0UserConfig.bat"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_environment.ps1"
set "APP_RC=%ERRORLEVEL%"
if not "%APP_RC%"=="0" goto :done
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
"%~dp0.venv\Scripts\python.exe" -B -E -s "%~dp0run_converter.py" %*
set "APP_RC=%ERRORLEVEL%"
:done
if not "%APP_RC%"=="0" (
    echo Converter launcher exited with code %APP_RC%.
    if not defined IMS_NO_PAUSE pause
)
exit /b %APP_RC%
