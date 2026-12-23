<#
.SYNOPSIS
    Starts ComfyUI backend + Mobile Web Studio on Windows (tuned for RTX 5090 32 GB VRAM).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_windows_5090.ps1 -ComfyDir C:\AI\ComfyUI
    powershell -ExecutionPolicy Bypass -File .\scripts\start_windows_5090.ps1 -ComfyDir C:\AI\ComfyUI -LowRam
    powershell -ExecutionPolicy Bypass -File .\scripts\start_windows_5090.ps1 -ComfyDir C:\AI\ComfyUI -BackendOnly
#>
[CmdletBinding()]
param(
    [string]$ComfyDir = "",
    [int]$Port = 8190,
    [int]$ComfyPort = 8188,
    [ValidateSet("rtx5090-32gb", "low-vram-24gb", "high-vram-96gb")]
    [string]$Profile = "rtx5090-32gb",
    [switch]$LowRam,
    [switch]$ClassicLowVram,
    [switch]$BackendOnly
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $ComfyDir) {
    $parentDir = Split-Path -Parent $ScriptDir
    if (Test-Path (Join-Path $parentDir "main.py")) {
        $ComfyDir = $parentDir
    } elseif ($env:COMFYUI_DIR -and (Test-Path (Join-Path $env:COMFYUI_DIR "main.py"))) {
        $ComfyDir = $env:COMFYUI_DIR
    } else {
        throw "Could not auto-detect ComfyUI directory. Pass -ComfyDir C:\path\to\ComfyUI"
    }
}

$ComfyDir = [System.IO.Path]::GetFullPath($ComfyDir)
if (-not (Test-Path (Join-Path $ComfyDir "main.py"))) {
    throw "main.py not found in $ComfyDir"
}

$VenvPython = Join-Path $ComfyDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Venv Python not found at $VenvPython. Run install_windows.ps1 first."
}

$ComfyLog = Join-Path $env:TEMP "comfyui_flux3_web_backend.log"
$ComfyErrLog = Join-Path $env:TEMP "comfyui_flux3_web_backend.err.log"
$WebLog = Join-Path $env:TEMP "flux3_web.log"
$WebErrLog = Join-Path $env:TEMP "flux3_web.err.log"
$PidFile = Join-Path $env:TEMP "flux_marigold_pids.json"

# Build verified ComfyUI memory & performance flags
$ExtraArgs = @()
switch ($Profile) {
    "rtx5090-32gb" {
        if ($ClassicLowVram) {
            $ExtraArgs = @("--disable-dynamic-vram", "--lowvram", "--reserve-vram", "3.0", "--fast", "fp8_matrix_mult", "cublas_ops")
        } else {
            $ExtraArgs = @("--enable-dynamic-vram", "--reserve-vram", "2.5", "--vram-headroom", "1.5", "--async-offload", "2", "--fast", "fp8_matrix_mult", "cublas_ops")
        }
    }
    "low-vram-24gb" {
        if ($ClassicLowVram) {
            $ExtraArgs = @("--disable-dynamic-vram", "--lowvram", "--reserve-vram", "3.0", "--cache-none", "--fast", "fp8_matrix_mult", "cublas_ops")
        } else {
            $ExtraArgs = @("--enable-dynamic-vram", "--reserve-vram", "3.0", "--vram-headroom", "2.0", "--async-offload", "2", "--cache-none", "--fast", "fp8_matrix_mult", "cublas_ops")
        }
    }
    "high-vram-96gb" {
        $ExtraArgs = @("--fast", "fp8_matrix_mult", "cublas_ops")
    }
}

if ($LowRam) {
    $ExtraArgs += "--fast-disk"
}

$env:COMFYUI_DIR = $ComfyDir
$env:COMFYUI_EXTRA_ARGS = ($ExtraArgs -join " ")

Write-Host "=== Starting ComfyUI ($Profile) ===" -ForegroundColor Cyan
Write-Host "ComfyDir : $ComfyDir"
Write-Host "Flags    : $($ExtraArgs -join ' ')"
Write-Host "Logs     : $ComfyLog"

$comfyArgs = @("main.py", "--listen", "127.0.0.1", "--port", "$ComfyPort", "--disable-auto-launch") + $ExtraArgs
$comfyProc = Start-Process -FilePath $VenvPython -ArgumentList $comfyArgs -WorkingDirectory $ComfyDir `
    -RedirectStandardOutput $ComfyLog -RedirectStandardError $ComfyErrLog -WindowStyle Hidden -PassThru

$ready = $false
$nodeUrl = "http://127.0.0.1:$ComfyPort/object_info/AlbedoDetailPreserve"
for ($i = 0; $i -lt 120; $i++) {
    if ($comfyProc.HasExited) {
        Write-Host "ERROR: ComfyUI exited early (code $($comfyProc.ExitCode)). Tail of error log:" -ForegroundColor Red
        if (Test-Path $ComfyErrLog) { Get-Content $ComfyErrLog -Tail 30 }
        if (Test-Path $ComfyLog) { Get-Content $ComfyLog -Tail 30 }
        exit 1
    }
    try {
        $resp = Invoke-WebRequest -Uri $nodeUrl -TimeoutSec 2 -UseBasicParsing
        if ($resp.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if (-not $ready) {
    throw "ComfyUI did not become ready on $nodeUrl within 120s. Check $ComfyLog and $ComfyErrLog"
}
Write-Host "ComfyUI ready (PID $($comfyProc.Id)) - AlbedoDetailPreserve registered." -ForegroundColor Green

$webPid = $null
if (-not $BackendOnly) {
    $serverPy = Join-Path $ComfyDir "web\server.py"
    if (-not (Test-Path $serverPy)) {
        throw "Web server not found at $serverPy"
    }
    Write-Host "`nStarting Mobile Web UI on port $Port..." -ForegroundColor Cyan
    $webArgs = @($serverPy, "--host", "0.0.0.0", "--port", "$Port", "--comfy-port", "$ComfyPort")
    $webProc = Start-Process -FilePath $VenvPython -ArgumentList $webArgs -WorkingDirectory $ComfyDir `
        -RedirectStandardOutput $WebLog -RedirectStandardError $WebErrLog -WindowStyle Hidden -PassThru

    $webReady = $false
    $statusUrl = "http://127.0.0.1:$Port/api/status"
    for ($i = 0; $i -lt 30; $i++) {
        if ($webProc.HasExited) {
            Write-Host "ERROR: Web UI exited early. Tail of error log:" -ForegroundColor Red
            if (Test-Path $WebErrLog) { Get-Content $WebErrLog -Tail 30 }
            exit 1
        }
        try {
            $st = Invoke-RestMethod -Uri $statusUrl -TimeoutSec 2
            if ($null -ne $st) {
                $webReady = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $webReady) {
        Write-Warning "Web UI started (PID $($webProc.Id)) but /api/status did not answer within 15s."
    } else {
        Write-Host "Web UI ready (PID $($webProc.Id))." -ForegroundColor Green
    }
    $webPid = $webProc.Id
}

$pidData = @{
    comfy_pid = $comfyProc.Id
    web_pid = $webPid
    comfy_port = $ComfyPort
    web_port = $Port
    comfy_dir = $ComfyDir
    profile = $Profile
}
$pidData | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host "`n=== Running ===" -ForegroundColor Green
Write-Host "  ComfyUI API : http://127.0.0.1:$ComfyPort"
if (-not $BackendOnly) {
    Write-Host "  Local UI    : http://127.0.0.1:$Port"
    try {
        $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
            Select-Object -ExpandProperty IPAddress -Unique
        foreach ($ip in $ips) {
            Write-Host "  LAN/Mobile  : http://${ip}:$Port"
        }
    } catch { }
}
Write-Host "  PID file    : $PidFile"
Write-Host "  Stop command: powershell -ExecutionPolicy Bypass -File `"$ScriptDir\stop_windows.ps1`""
