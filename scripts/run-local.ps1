<#
.SYNOPSIS
  Start local Lab Digit OCR full stack (CPU ONNX Backend :8088 + Static Frontend :5173).
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "[1/2] Starting CPU ONNX Backend via Docker Compose (http://127.0.0.1:8088)..."
Set-Location $RepoRoot
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw "Failed to start backend container." }

Write-Host "[2/2] Starting Frontend Dev Server (http://127.0.0.1:5173)..."
$env:VITE_API_BASE_URL = "http://127.0.0.1:8088"
Set-Location (Join-Path $RepoRoot "frontend")
if (-not (Test-Path "node_modules")) {
    npm install
}
npm run dev -- --host 127.0.0.1 --port 5173
