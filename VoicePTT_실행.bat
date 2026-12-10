@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo  VoicePTT Launcher - Shared vLLM Mode (No Web UI)
echo ========================================================

echo [1/2] Checking vLLM Cohere ASR server...
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 goto VLLM_OK

echo [1/2] Starting vLLM server...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0vllm_server\start_vllm.ps1" -Model 2b
if not errorlevel 1 goto VLLM_OK

echo [ERROR] vLLM server failed to start. Check Docker Desktop and try again.
pause
exit /b 1

:VLLM_OK
echo [1/2] vLLM server ready at http://127.0.0.1:8000
echo [2/2] Starting VoicePTT tray client...
set "PYTHONUTF8=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
if exist "%~dp0.venv\Scripts\pythonw.exe" goto run_ptt
echo [ERROR] .venv\Scripts\pythonw.exe not found.
pause
exit /b 1
:run_ptt
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0voice_ptt\ptt_client.py"
