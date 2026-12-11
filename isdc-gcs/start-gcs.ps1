param(
    [switch]$Simulate,
    [switch]$BenchMode,
    [ValidateSet("auto", "max", "eco")]
    [string]$PowerProfile = "max"
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Exe = Join-Path $Root "target\release\isdc-gcs.exe"

if (-not (Test-Path $Exe)) {
    Write-Host "Release binary not found. Running setup-laptop.ps1 first..." -ForegroundColor Yellow
    & (Join-Path $Root "setup-laptop.ps1")
}

$ArgsList = @("--power-profile", $PowerProfile)
if ($Simulate) { $ArgsList += "--simulate" }
if ($BenchMode) { $ArgsList += "--bench-mode" }

Write-Host "Launching isdc-gcs.exe $($ArgsList -join ' ')" -ForegroundColor Cyan
& $Exe @ArgsList
