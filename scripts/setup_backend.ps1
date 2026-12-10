# AI-Detect: one-time setup of the backend on a Windows computer (Member 5).
# Installs what is missing (Python 3.12, Git + Git LFS, FFmpeg), gets the project and the
# model weights, installs the Python packages into backend\venv, creates a Desktop shortcut
# "AI-Detect backend" and starts the backend. Safe to run again: finished steps are skipped.
#
# Run it with scripts\SETUP_AI_DETECT.bat. If this file is inside a cloned repository it uses
# that copy; otherwise it clones the repository to %USERPROFILE%\AI_Detect.

try { Start-Transcript -Path (Join-Path $env:TEMP "ai_detect_setup_log.txt") -Append | Out-Null } catch {}
$ErrorActionPreference = "Continue"   # native tools write progress to stderr; exit codes are checked instead
$Repo = "https://github.com/althubaitilayan-collab/AI_Detect.git"
$Here = Split-Path -Parent $PSScriptRoot                     # repository root if run from scripts\
if (Test-Path (Join-Path $Here ".git")) { $Dir = $Here } else { $Dir = Join-Path $HOME "AI_Detect" }

function Step($t) { Write-Host ""; Write-Host "=== $t ===" -ForegroundColor Cyan }
function Ok($t)   { Write-Host "  [OK] $t" -ForegroundColor Green }
function Fail($t) { Write-Host "  [FAIL] $t" -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Py {
    # simple function: every argument (also -m, --version) arrives in $args
    $pre = @(); if ($script:py.Count -gt 1) { $pre = $script:py[1..($script:py.Count - 1)] }
    & $script:py[0] @pre @args }

function Find-Python {
    if (Have "py") {
        foreach ($v in "3.12", "3.11", "3.13") {
            & py "-$v" -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) { return ,@("py", "-$v") }
        }
    }
    foreach ($exe in "python", "python3") {
        if (Have $exe) {
            $ver = & $exe -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver -match "^3\.(11|12|13)$") { return ,@($exe) }
        }
    }
    return $null
}

function Winget-Install($id, $name) {
    if (-not (Have "winget")) { Fail "winget is not available. Install $name manually, then run this script again." }
    Write-Host "  installing $name ..."
    winget install --id $id -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
    Refresh-Path
}

# ------------------------------------------------------------------ 1. tools
Step "1/5 Checking tools (project folder: $Dir)"
$script:py = Find-Python
if (-not $py) { Winget-Install "Python.Python.3.12" "Python 3.12"; $script:py = Find-Python }
if (-not $py) { Fail "Python 3.11-3.13 not found. Close this window, open it again and rerun (PATH update)." }
Ok ("Python: " + (Py --version))

if (-not (Have "git")) { Winget-Install "Git.Git" "Git" }
if (-not (Have "git")) { Fail "Git not found after install. Close this window and run the script again." }
Ok (git --version)
git lfs version *> $null
if ($LASTEXITCODE -ne 0) { Winget-Install "GitHub.GitLFS" "Git LFS" }
git lfs install | Out-Null
Ok "Git LFS ready"

if (-not (Have "ffmpeg")) { Winget-Install "Gyan.FFmpeg" "FFmpeg" }
if (-not (Have "ffmpeg")) { Write-Host "  [WARN] ffmpeg not on PATH yet - close this window and run the script again." -ForegroundColor Yellow }
else { Ok "FFmpeg ready" }

# ------------------------------------------------------------------ 2. project
Step "2/5 Downloading the project to $Dir"
if (-not (Test-Path (Join-Path $Dir ".git"))) {
    Write-Host "  A GitHub sign-in window may open (the repository is private): sign in with your account."
    $env:GIT_LFS_SKIP_SMUDGE = "1"
    git clone $Repo $Dir
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE
    if ($LASTEXITCODE -ne 0) { Fail "git clone failed (sign-in or network)." }
} else {
    Push-Location $Dir; git pull; Pop-Location
}
Ok "project downloaded"

Step "3/5 Downloading the model weights (Git LFS, about 70 MB)"
Push-Location $Dir
git lfs pull
Pop-Location
$w = Join-Path $Dir "models\visual\member2_v2_facecrop\efficientnet_weights_v2.pth"
if ((Test-Path $w) -and ((Get-Item $w).Length -gt 10MB)) { Ok ("visual weights {0:N0} MB" -f ((Get-Item $w).Length / 1MB)) }
else { Fail "visual weights were not downloaded (still a Git LFS pointer). Run the script again." }

# ------------------------------------------------------------------ 3. packages
Step "4/5 Installing Python packages (first time: 10-20 minutes)"
$venv = Join-Path $Dir "backend\venv"
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) { Py -m venv $venv }
$vpy = Join-Path $venv "Scripts\python.exe"
& $vpy -m pip install --upgrade pip --default-timeout 120 | Out-Host
& $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --default-timeout 300 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed (network). Run the script again." }
& $vpy -m pip install -r (Join-Path $Dir "backend\requirements.txt") --default-timeout 300 | Out-Host
if ($LASTEXITCODE -ne 0) { Fail "package install failed (network). Run the script again." }
Ok "packages installed"

# ------------------------------------------------------------------ 4. shortcut
$bat = Join-Path $Dir "scripts\start_backend.bat"
if (-not (Test-Path $bat)) { Fail "scripts\start_backend.bat not found in $Dir (old copy of the project?). Run 'git pull' and try again." }
$lnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "AI-Detect backend.lnk"
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk); $s.TargetPath = $bat; $s.WorkingDirectory = $Dir; $s.Save()
Ok "Desktop shortcut 'AI-Detect backend' created"

# ------------------------------------------------------------------ 5. start
Step "5/5 Starting the backend"
Write-Host "  Wait for 'Application startup complete', then the AI-Detect popup shows 'online'."
Start-Process -FilePath $bat
Write-Host ""
Write-Host "Done. Next time double-click 'AI-Detect backend' on the Desktop" -ForegroundColor Green
Write-Host "(or run scripts\AUTOSTART_ON.bat once to start it automatically when you sign in)." -ForegroundColor Green
Read-Host "Press Enter to close this window"
