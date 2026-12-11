@echo off
setlocal
title ComfyUI - Estudio Video IA Local (RTX 5070 Ti)

for %%I in ("%~dp0..") do set "ROOT_DIR=%%~fI"
cd /d "%ROOT_DIR%"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se encontro .venv\Scripts\python.exe en %ROOT_DIR%
    pause
    exit /b 1
)

if not exist "ComfyUI\main.py" (
    echo [ERROR] No se encontro ComfyUI\main.py en %ROOT_DIR%
    pause
    exit /b 1
)

echo ============================================================================
echo   Estudio de Video IA Local - ComfyUI (RTX 5070 Ti 16 GB Blackwell)
echo   URL local : http://127.0.0.1:8188
echo   Modelos   : %ROOT_DIR%\models
echo ============================================================================
echo.

".venv\Scripts\python.exe" ComfyUI\main.py --listen 127.0.0.1 --port 8188 --enable-manager --preview-method auto %*

echo.
echo [INFO] ComfyUI ha finalizado con codigo %ERRORLEVEL%.
pause
