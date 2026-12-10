@echo off
set "PYTHONUTF8=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
cd /d "%~dp0"
set "VENV_PYTHONW=%~dp0..\.venv\Scripts\pythonw.exe"
if exist "%VENV_PYTHONW%" goto run_ptt
echo [ERROR] Python executable not found: %VENV_PYTHONW%
pause
exit /b 1
:run_ptt
start "" "%VENV_PYTHONW%" "%~dp0ptt_client.py"
