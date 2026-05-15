@echo off
REM Script para activar el venv y arrancar el servidor uvicorn en Windows CMD
SET "HOST=127.0.0.1"
SET "PORT=8082"
PUSHD %~dp0
IF EXIST .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
) ELSE (
    echo No se encontró .venv\Scripts\activate.bat
)
echo Arrancando uvicorn en %HOST%:%PORT%...
python -m uvicorn server:app --host %HOST% --port %PORT%
POPD
