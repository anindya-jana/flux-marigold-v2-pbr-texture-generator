<#
.SYNOPSIS
    Windows installer for FLUX.2 + Marigold V2 Native 2K PBR Studio (optimized for RTX 5090 32 GB VRAM).

.DESCRIPTION
    Clones ComfyUI (optional), creates a Python venv, installs PyTorch CUDA wheels (cu128 default for
    Blackwell sm_120 / RTX 5090), installs ComfyUI-MakeSeamlessTexture, copies custom nodes, workflows,
    mobile Web UI, and scripts, applies the selected VRAM profile via tune_params.py, and checks models.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install_windows.ps1 -ComfyDir C:\AI\ComfyUI -Profile rtx5090-32gb
#>
[CmdletBinding()]
param(
    [string]$ComfyDir = (Join-Path (Get-Location).Path "ComfyUI"),
    [ValidateSet("rtx5090-32gb", "high-vram-96gb", "low-vram-24gb")]
    [string]$Profile = "rtx5090-32gb",
    [ValidateSet("cu128", "cu130")]
    [string]$CudaWheel = "cu128",
    [switch]$SkipComfyClone,
    [switch]$SkipTorchInstall
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Require-Command($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command '$Name' not found in PATH. Please install it first."
    }
}

Write-Host "=== FLUX.2 + Marigold V2 PBR Studio - Windows Installer ===" -ForegroundColor Cyan
Write-Host "Profile    : $Profile"
Write-Host "CUDA wheel : $CudaWheel"
Write-Host "Target dir : $ComfyDir"

Require-Command "git"
Require-Command "python"

# Detect GPU VRAM & system RAM
try {
    $gpuLine = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1
    if ($gpuLine) {
        Write-Host "GPU        : $gpuLine" -ForegroundColor Green
    } else {
        Write-Warning "nvidia-smi returned no GPU info. Make sure NVIDIA drivers are installed."
    }
} catch {
    Write-Warning "Could not run nvidia-smi. Make sure NVIDIA drivers are installed."
}

try {
    $cs = Get-CimInstance Win32_ComputerSystem
    $ramGb = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)
    Write-Host "System RAM : $ramGb GB"
    if ($Profile -eq "rtx5090-32gb" -and $ramGb -lt 48) {
        Write-Warning ("Detected $ramGb GB system RAM (< 48 GB). FLUX.2 [dev] FP8 is ~33.8 GB; " +
            "when launching, pass -LowRam to start_windows_5090.ps1 to enable --fast-disk streaming on NVMe SSD.")
    }
} catch {
    Write-Warning "Could not detect total system RAM."
}

# 1. Clone ComfyUI if needed
$ComfyDir = [System.IO.Path]::GetFullPath($ComfyDir)
if (-not (Test-Path (Join-Path $ComfyDir "main.py"))) {
    if ($SkipComfyClone) {
        throw "ComfyUI not found at $ComfyDir (and -SkipComfyClone was specified)."
    }
    Write-Host "`n[1/6] Cloning Comfy-Org/ComfyUI..." -ForegroundColor Yellow
    $parent = Split-Path -Parent $ComfyDir
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    & git clone https://github.com/Comfy-Org/ComfyUI.git $ComfyDir
    if ($LASTEXITCODE -ne 0) { throw "git clone ComfyUI failed." }
} else {
    Write-Host "`n[1/6] Existing ComfyUI detected at $ComfyDir" -ForegroundColor Green
}

# 2. Create venv
$VenvDir = Join-Path $ComfyDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "`n[2/6] Creating Python virtual environment at $VenvDir..." -ForegroundColor Yellow
    & python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed." }
} else {
    Write-Host "`n[2/6] Existing venv found at $VenvDir" -ForegroundColor Green
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

# 3. Install PyTorch + dependencies
if (-not $SkipTorchInstall) {
    Write-Host "`n[3/6] Installing PyTorch ($CudaWheel)..." -ForegroundColor Yellow
    $indexUrl = "https://download.pytorch.org/whl/$CudaWheel"
    & $VenvPython -m pip install torch torchvision torchaudio --index-url $indexUrl
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed." }
} else {
    Write-Host "`n[3/6] Skipping PyTorch install (-SkipTorchInstall)" -ForegroundColor DarkGray
}

Write-Host "`n[4/6] Installing ComfyUI and PBR Studio Python requirements..." -ForegroundColor Yellow
& $VenvPython -m pip install -r (Join-Path $ComfyDir "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "ComfyUI requirements install failed." }
& $VenvPython -m pip install -r (Join-Path $RepoDir "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "PBR Studio requirements install failed." }

# 4. Install ComfyUI-MakeSeamlessTexture
$SeamlessDir = Join-Path $ComfyDir "custom_nodes\ComfyUI-MakeSeamlessTexture"
if (-not (Test-Path $SeamlessDir)) {
    Write-Host "`n[5/6] Cloning ComfyUI-MakeSeamlessTexture..." -ForegroundColor Yellow
    & git clone https://github.com/SparknightLLC/ComfyUI-MakeSeamlessTexture.git $SeamlessDir
    if ($LASTEXITCODE -ne 0) { throw "git clone ComfyUI-MakeSeamlessTexture failed." }
} else {
    Write-Host "`n[5/6] ComfyUI-MakeSeamlessTexture already installed." -ForegroundColor Green
}

# 5. Copy custom nodes, workflows, web UI, and scripts
Write-Host "`n[6/6] Installing custom nodes, workflows, Web UI, and scripts..." -ForegroundColor Yellow
$CustomNodeDst = Join-Path $ComfyDir "custom_nodes\flux3_pbr_utils"
$WorkflowsDst = Join-Path $ComfyDir "workflows"
$WebDst = Join-Path $ComfyDir "web"
$WinScriptsDst = Join-Path $ComfyDir "scripts"

New-Item -ItemType Directory -Force -Path $CustomNodeDst, $WorkflowsDst, $WebDst, $WinScriptsDst | Out-Null

Copy-Item -Force (Join-Path $RepoDir "custom_nodes\flux3_pbr_utils\__init__.py") $CustomNodeDst
Copy-Item -Force (Join-Path $RepoDir "workflows\*.json") $WorkflowsDst

# Preserve existing web\history.db and web\thumbs\ if present
Copy-Item -Force (Join-Path $RepoDir "web\server.py") $WebDst
Copy-Item -Force (Join-Path $RepoDir "web\index.html") $WebDst
Copy-Item -Force (Join-Path $RepoDir "web\start_web.sh") $WebDst
Copy-Item -Force (Join-Path $RepoDir "web\stop_web.sh") $WebDst

Copy-Item -Force (Join-Path $RepoDir "scripts\*.py") $ComfyDir
Copy-Item -Force (Join-Path $RepoDir "scripts\start_windows_5090.ps1") $WinScriptsDst
Copy-Item -Force (Join-Path $RepoDir "scripts\stop_windows.ps1") $WinScriptsDst

# Apply VRAM profile to workflows
Write-Host "`nApplying VRAM profile '$Profile'..." -ForegroundColor Cyan
& $VenvPython (Join-Path $ComfyDir "tune_params.py") --comfy-dir $ComfyDir --vram-profile $Profile
if ($LASTEXITCODE -ne 0) { throw "tune_params.py failed." }

# Run model check (non-fatal during install so user gets full checklist)
Write-Host "`nChecking models under $ComfyDir\models..." -ForegroundColor Cyan
& $VenvPython (Join-Path $ComfyDir "check_models.py") --comfy-dir $ComfyDir
$modelsRc = $LASTEXITCODE

Write-Host "`n=== Installation Complete ===" -ForegroundColor Green
if ($modelsRc -ne 0) {
    Write-Host "Next step: download the MISSING model files listed above into $ComfyDir\models\" -ForegroundColor Yellow
}
Write-Host "Start backend + Web UI:"
Write-Host "  powershell -ExecutionPolicy Bypass -File `"$WinScriptsDst\start_windows_5090.ps1`" -ComfyDir `"$ComfyDir`" -Profile $Profile" -ForegroundColor White
Write-Host "Stop backend + Web UI:"
Write-Host "  powershell -ExecutionPolicy Bypass -File `"$WinScriptsDst\stop_windows.ps1`"" -ForegroundColor White
