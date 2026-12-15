<#
.SYNOPSIS
  Build & Deploy Lab Digit OCR Backend to Google Cloud Run ($0 Free-Tier Settings) on Windows PowerShell.
.EXAMPLE
  .\cloud-run-deploy.ps1 -ProjectId "my-lab-project" -Region "asia-northeast3" -AllowedOrigins "https://lab-digit-ocr.pages.dev"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,
    [string]$Region = "asia-east1",
    [string]$RepoName = "lab-digit-ocr",
    [string]$ServiceName = "lab-digit-ocr-api",
    [string]$AllowedOrigins = "https://lab-digit-ocr.pages.dev,https://*.pages.dev,http://localhost:5173"
)

$ErrorActionPreference = "Stop"

$BackendDir = Split-Path -Parent $PSScriptRoot
$RecognizerPath = Join-Path $BackendDir "models\recognizer.onnx"
if (-not (Test-Path $RecognizerPath)) {
    throw "Missing $RecognizerPath. Complete Stage 1 ONNX export first."
}

$ImageUri = "$Region-docker.pkg.dev/$ProjectId/$RepoName/$ServiceName`:latest"

Write-Host "[1/3] Building slim CPU-only Docker image ($ImageUri)..."
docker build -t $ImageUri $BackendDir
if ($LASTEXITCODE -ne 0) { throw "Docker build failed." }

$SizeBytes = [int64](docker image inspect $ImageUri --format "{{.Size}}")
$SizeMB = [math]::Round($SizeBytes / 1MB, 1)
Write-Host "      Built image size: $SizeMB MB (Constraint: < 500 MB)"
if ($SizeMB -ge 500) {
    throw "Image size $SizeMB MB exceeds 0.5 GB free-tier limit! Aborting deploy."
}

Write-Host "[2/3] Pushing image to Artifact Registry..."
gcloud auth configure-docker "$Region-docker.pkg.dev" --quiet
docker push $ImageUri
if ($LASTEXITCODE -ne 0) { throw "Docker push failed." }

Write-Host "[3/3] Deploying to Cloud Run (min-instances=0, 1 vCPU, 1 GiB, CPU-only)..."
gcloud run deploy $ServiceName `
    --project=$ProjectId `
    --region=$Region `
    --image=$ImageUri `
    --platform=managed `
    --allow-unauthenticated `
    --min-instances=0 `
    --max-instances=3 `
    --cpu=1 `
    --memory=1Gi `
    --cpu-boost `
    --concurrency=2 `
    --timeout=180 `
    --set-env-vars="^@^CONFIDENCE_THRESHOLD=0.95@MAX_UPLOAD_MB=10@MAX_CELLS_PER_IMAGE=800@ALLOWED_ORIGINS=$AllowedOrigins"
if ($LASTEXITCODE -ne 0) { throw "Cloud Run deploy failed." }

$ServiceUrl = gcloud run services describe $ServiceName --project=$ProjectId --region=$Region --format="value(status.url)"
Write-Host "[OK] Deployed Cloud Run URL: $ServiceUrl"
