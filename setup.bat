@echo off
REM One-time setup: creates a virtual environment and installs dependencies.
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
python -m edge.gen_cert
echo.
echo Setup complete. Run run.bat to start the edge server.
pause
exit /b 0
:error
echo Setup failed. See the messages above.
pause
exit /b 1
