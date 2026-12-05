@echo off
REM Starts the edge server over HTTPS on port 8443.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m edge.app %*
pause
