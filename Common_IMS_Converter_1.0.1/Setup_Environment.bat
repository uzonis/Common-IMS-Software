@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_environment.ps1" %*
set "SETUP_RC=%ERRORLEVEL%"
if not defined IMS_NO_PAUSE pause
exit /b %SETUP_RC%
