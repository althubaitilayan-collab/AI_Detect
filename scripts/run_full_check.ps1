<#
AI-Detect: full-system check with the REAL models (Member 5, tasks 29-30).

Runs, in order:
  1. prerequisite checks (FFmpeg, model weights downloaded by Git LFS, test videos)
  2. backend unit tests (Member 4)
  3. starts the backend (or reuses one already running on port 8000)
  4. end-to-end tests: frontend client + running backend (Member 5)
  5. full-system evaluation on the 240 test videos (Member 1's test split)
and writes everything to frontend\results\.

Usage (from the repository root, in PowerShell):
  .\scripts\run_full_check.ps1 -TestVideos "C:\path\to\test_videos_240" -WildLabels "C:\path\wild\labels.csv" -Tag v2

If PowerShell blocks the script, run this once in the same window:
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#>
param(
    [string]$TestVideos = "",
    [string]$WildLabels = "",
    [string]$Tag = "current",
    [int]$Port = 8000,
    [switch]$SkipEvaluation
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot

# Same settings as the Docker image and CI (Member 4): v4 audio model, repo root on the path
# (backend/app/visual_model_v2.py imports data_pipeline.frames from the repository root).
$env:AI_AUDIO_VERSION = "v4"
$env:PYTHONPATH = "$Root;$(Join-Path $Root 'backend')"
Set-Location $Root
$Results = Join-Path $Root "frontend/results"
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmm"
$Summary = New-Object System.Collections.Generic.List[string]
$Failed = 0

function Step($text) { Write-Host ""; Write-Host "=== $text ===" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "  [OK]   $text" -ForegroundColor Green; $Summary.Add("OK    $text") }
function Bad($text)  { Write-Host "  [FAIL] $text" -ForegroundColor Red; $Summary.Add("FAIL  $text"); $script:Failed++ }
function Warn($text) { Write-Host "  [WARN] $text" -ForegroundColor Yellow; $Summary.Add("WARN  $text") }

function Test-Backend($url) {
    try { return (Invoke-WebRequest -Uri "$url/docs" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 }
    catch { return $false }
}

# Python: the backend virtual environment if it exists, otherwise python on PATH
$Py = Join-Path $Root "backend/venv/Scripts/python.exe"
if (-not (Test-Path $Py)) { $Py = Join-Path $Root "backend/venv/bin/python" }
if (-not (Test-Path $Py)) { $Py = "python" }
$Api = "http://localhost:$Port"
$env:AI_DETECT_API = $Api

# ------------------------------------------------------------------ 1. prerequisites
Step "1/5 Prerequisites"
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Ok "FFmpeg found" } else { Bad "FFmpeg not found in PATH (install it, restart the terminal)" }

$Weights = Join-Path $Root "models/visual/member2_v2_facecrop/efficientnet_weights_v2.pth"
if (Test-Path $Weights) {
    $mb = [math]::Round((Get-Item $Weights).Length / 1MB, 1)
    if ($mb -gt 10) { Ok "Visual weights downloaded ($mb MB)" } else { Bad "Visual weights are a Git LFS pointer ($mb MB). Run: git lfs install; git lfs pull" }
} else { Bad "Visual weights file missing" }

if (-not $SkipEvaluation) {
    if ($TestVideos -and (Test-Path (Join-Path $TestVideos "manifest.csv"))) {
        $n = (Get-ChildItem $TestVideos -Filter *.mp4).Count
        Ok "Test videos found: $n (+ manifest.csv)"
    } else {
        Warn "No -TestVideos folder with manifest.csv given: evaluation will be skipped"
        $SkipEvaluation = $true
    }
}
& $Py -m pip install -q -r (Join-Path $Root "frontend/requirements-test.txt") 2>$null | Out-Null

# ------------------------------------------------------------------ 2. backend unit tests
Step "2/5 Backend unit tests (Member 4)"
Push-Location (Join-Path $Root "backend")
& $Py -m pytest tests -q 2>&1 | Tee-Object -FilePath (Join-Path $Results "backend_tests_$Stamp.log")
$code = $LASTEXITCODE
Pop-Location
if ($code -eq 0) { Ok "Backend unit tests passed" } else { Bad "Backend unit tests failed (see backend_tests_$Stamp.log)" }

# ------------------------------------------------------------------ 3. backend up
Step "3/5 Backend"
$Started = $null
if (Test-Backend $Api) {
    Ok "Reusing the backend already running at $Api"
} else {
    Write-Host "  Starting the backend (first start loads the models, may take a few minutes)..."
    $out = Join-Path $Results "backend_$Stamp.out.log"
    $err = Join-Path $Results "backend_$Stamp.err.log"
    $Started = Start-Process -FilePath $Py -ArgumentList "-m", "uvicorn", "app.main:app", "--port", "$Port" `
        -WorkingDirectory (Join-Path $Root "backend") -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $up = $false
    for ($i = 0; $i -lt 180; $i++) {
        if (Test-Backend $Api) { $up = $true; break }
        if ($Started.HasExited) { break }
        Start-Sleep -Seconds 2
    }
    if ($up) { Ok "Backend started at $Api" } else { Bad "Backend did not start (see backend_$Stamp.err.log)" }
}

try {
    if (Test-Backend $Api) {
        # ---------------------------------------------------------- 4. end-to-end tests
        Step "4/5 End-to-end tests (Member 5)"
        & $Py -m pytest (Join-Path $Root "frontend/tests") -v 2>&1 | Tee-Object -FilePath (Join-Path $Results "e2e_tests_$Stamp.log")
        if ($LASTEXITCODE -eq 0) { Ok "End-to-end tests passed" } else { Bad "End-to-end tests failed (see e2e_tests_$Stamp.log)" }

        # ---------------------------------------------------------- 5. evaluation
        Step "5/5 Full-system evaluation"
        if ($SkipEvaluation) {
            Warn "Evaluation skipped"
        } else {
            & $Py (Join-Path $Root "frontend/tools/evaluate_system.py") --videos $TestVideos --api $Api --out-dir $Results --tag $Tag
            if ($LASTEXITCODE -eq 0) { Ok "Evaluation finished (system_eval_*.md in frontend\results)" } else { Bad "Evaluation failed" }
        }
        if ($WildLabels) {
            & $Py (Join-Path $Root "frontend/tools/evaluate_system.py") --labels $WildLabels --api $Api --out-dir $Results --tag $Tag
            if ($LASTEXITCODE -eq 0) { Ok "In-the-wild evaluation finished (wild_eval_*.md)" } else { Bad "In-the-wild evaluation failed" }
        }
    }
}
finally {
    if ($Started -and -not $Started.HasExited) { Stop-Process -Id $Started.Id -Force; Write-Host "  Backend stopped." }
}

# ------------------------------------------------------------------ summary
Step "Summary"
$Summary | ForEach-Object { Write-Host "  $_" }
$Summary | Set-Content -Path (Join-Path $Results "summary_$Stamp.txt") -Encoding UTF8
Write-Host ""
if ($Failed -eq 0) { Write-Host "ALL CHECKS PASSED. Send frontend\results\system_eval_*.md for the report." -ForegroundColor Green }
else { Write-Host "$Failed check(s) failed. Send the logs in frontend\results\ to fix them." -ForegroundColor Red }
exit $Failed
