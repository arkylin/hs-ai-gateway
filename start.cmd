@echo off
rem Windows: double-click to start the gateway in this window.
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" start.py %*
) else (
  python start.py %*
)
if errorlevel 1 pause
