<#
AI-Detect: start everything for the demo / presentation (Member 5).

  .\scripts\start_demo.ps1 -DemoVideos "C:\path\to\demo_videos"

1. starts the backend (or reuses the one already running on port 8000)
2. serves the demo videos at http://localhost:8080 so the extension analyzes the EXACT files
3. sends one warm-up request (the first request after start-up is slower)
4. opens the demo page in Chrome
Press Ctrl+C in this window to stop everything.
#>
param(
    [Parameter(Mandatory = $true)][string]$DemoVideos,
    [int]$Port = 8000,
    [int]$DemoPort = 8080
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot

# Same settings as the Docker image and CI (Member 4): v4 audio model, repo root on the path
# (backend/app/visual_model_v2.py imports data_pipeline.frames from the repository root).
$env:AI_AUDIO_VERSION = "v4"
$env:PYTHONPATH = "$Root;$(Join-Path $Root 'backend')"
$Py = Join-Path $Root "backend/venv/Scripts/python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }
$Api = "http://localhost:$Port"

function Test-Up($url) { try { (Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $false } }

$procs = @()
if (Test-Up "$Api/docs") {
    Write-Host "Backend already running at $Api" -ForegroundColor Green
} else {
    Write-Host "Starting the backend... (first start can take a few minutes)"
    $procs += Start-Process -FilePath $Py -ArgumentList "-m", "uvicorn", "app.main:app", "--port", "$Port" `
        -WorkingDirectory (Join-Path $Root "backend") -PassThru
    for ($i = 0; $i -lt 180 -and -not (Test-Up "$Api/docs"); $i++) { Start-Sleep -Seconds 2 }
    if (Test-Up "$Api/docs") { Write-Host "Backend is running at $Api" -ForegroundColor Green }
    else { Write-Host "Backend did not start. Check the backend window." -ForegroundColor Red; exit 1 }
}

Write-Host "Serving demo videos from $DemoVideos at http://localhost:$DemoPort"
$opts = @{ FilePath = $Py; ArgumentList = @("-m", "http.server", "$DemoPort"); WorkingDirectory = $DemoVideos; PassThru = $true }
if ($PSVersionTable.PSEdition -eq "Desktop" -or $IsWindows) { $opts.WindowStyle = "Hidden" }   # Windows only
$procs += Start-Process @opts

# warm-up: analyze one demo video once
$first = Get-ChildItem $DemoVideos -Filter *.mp4 | Select-Object -First 1
if ($first) {
    Write-Host "Warm-up request with $($first.Name)..."
    try { & curl.exe -s -o NUL -F "file=@$($first.FullName);type=video/mp4" "$Api/analyze"; Write-Host "Warm-up done." -ForegroundColor Green }
    catch { Write-Host "Warm-up skipped." }
}

try { Start-Process "http://localhost:$DemoPort/" } catch { Write-Host "Open http://localhost:$DemoPort/ in Chrome." }
Write-Host ""
Write-Host "READY. In Chrome: click a video in the list, then click the AI-Detect icon and press Analyze." -ForegroundColor Cyan
Write-Host "Press Ctrl+C here to stop."
try { while ($true) { Start-Sleep -Seconds 5 } }
finally { $procs | Where-Object { -not $_.HasExited } | ForEach-Object { Stop-Process -Id $_.Id -Force } }
