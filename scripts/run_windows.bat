@echo off
REM ─────────────────────────────────────────────────────────────────
REM  Emotive-Live — Windows Launcher
REM  Double-click this file or run from Command Prompt.
REM ─────────────────────────────────────────────────────────────────

echo.
echo  ╔══════════════════════════════════════╗
echo  ║         Emotive-Live v1.0            ║
echo  ║   Local Multimodal AI Pipeline       ║
echo  ╚══════════════════════════════════════╝
echo.

REM Check Ollama is running
echo [1/3] Checking Ollama...
curl -s http://localhost:11434/api/tags >nul 2>&1
IF ERRORLEVEL 1 (
    echo      Ollama not detected. Starting Ollama in background...
    start /b ollama serve
    timeout /t 3 /nobreak >nul
) ELSE (
    echo      Ollama is running. OK
)

REM Check if Mistral model is available
echo [2/3] Verifying Mistral model...
ollama list | findstr /i "mistral" >nul 2>&1
IF ERRORLEVEL 1 (
    echo      Mistral not found. Pulling mistral:7b-instruct-q4_K_M ...
    echo      This is a one-time ~4GB download. Please wait.
    ollama pull mistral:7b-instruct-q4_K_M
)

echo [3/3] Starting Emotive-Live...
echo      Press Q in the camera window to quit, or Ctrl+C here.
echo.

python src\main.py %*

echo.
echo  Emotive-Live has stopped.
pause
