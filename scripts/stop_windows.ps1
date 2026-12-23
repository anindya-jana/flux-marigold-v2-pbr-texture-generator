<#
.SYNOPSIS
    Cleanly interrupts ComfyUI queue and stops ComfyUI + Web UI started by start_windows_5090.ps1.
#>
[CmdletBinding()]
param(
    [int]$ComfyPort = 8188
)

$ErrorActionPreference = "Continue"
$PidFile = Join-Path $env:TEMP "flux_marigold_pids.json"

$comfyPid = $null
$webPid = $null
if (Test-Path $PidFile) {
    try {
        $data = Get-Content -Path $PidFile -Raw | ConvertFrom-Json
        $comfyPid = $data.comfy_pid
        $webPid = $data.web_pid
        if ($data.comfy_port) { $ComfyPort = [int]$data.comfy_port }
    } catch {
        Write-Warning "Could not parse $PidFile"
    }
}

# Interrupt & clear ComfyUI queue cleanly
try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$ComfyPort/interrupt" -TimeoutSec 3 | Out-Null
    Write-Host "Interrupted active ComfyUI job (if any)."
} catch { }

try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$ComfyPort/queue" `
        -ContentType "application/json" -Body '{"clear":true}' -TimeoutSec 3 | Out-Null
    Write-Host "Cleared ComfyUI queue."
} catch { }

function Stop-SavedPid($Label, $ProcId) {
    if (-not $ProcId) { return }
    $proc = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
    if ($null -eq $proc) {
        Write-Host "$Label (PID $ProcId) is not running."
        return
    }
    Write-Host "Stopping $Label (PID $ProcId)..."
    Stop-Process -Id $ProcId -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 20; $i++) {
        if ($null -eq (Get-Process -Id $ProcId -ErrorAction SilentlyContinue)) {
            Write-Host "$Label stopped." -ForegroundColor Green
            return
        }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "Force-stopping $Label (PID $ProcId)..." -ForegroundColor Yellow
    Stop-Process -Id $ProcId -Force -ErrorAction SilentlyContinue
}

Stop-SavedPid "Web UI" $webPid
Stop-SavedPid "ComfyUI" $comfyPid

if (Test-Path $PidFile) {
    Remove-Item -Force $PidFile -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 1
try {
    $gpu = & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>$null
    if ($gpu) {
        Write-Host "GPU Status: $gpu" -ForegroundColor Cyan
    }
} catch { }
