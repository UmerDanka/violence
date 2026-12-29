@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m q1 dashboard --open
if errorlevel 1 pause
