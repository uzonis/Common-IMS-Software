@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0Setup_Environment.bat" -Repair
exit /b %ERRORLEVEL%
