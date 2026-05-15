#!/usr/bin/env pwsh
# Script para activar el venv y arrancar el servidor uvicorn
param(
    [string]$RunHost = '127.0.0.1',
    [int]$RunPort = 8082
)

Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
Push-Location $PSScriptRoot
if (Test-Path .\.venv\Scripts\Activate.ps1) {
    & .\.venv\Scripts\Activate.ps1
} elseif (Test-Path .\.venv\Scripts\Activate) {
    & .\.venv\Scripts\Activate
}

Write-Output "Arrancando uvicorn en ${RunHost}:${RunPort}..."
python -m uvicorn server:app --host $RunHost --port $RunPort
Pop-Location
