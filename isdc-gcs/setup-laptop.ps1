# Zero-Prerequisite Windows Laptop Setup for ISDC-GCS
# Run on any fresh Windows 10/11 laptop after cloning from GitHub:
#   powershell -ExecutionPolicy Bypass -File .\setup-laptop.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== ISDC 2027 Elastic Mesh GCS - Laptop Setup ===" -ForegroundColor Cyan

# 1. Check / Install Rust + Cargo
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] Rust/Cargo not found. Installing via winget (Rustlang.Rustup)..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
        $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
    } else {
        Write-Error "winget not found. Please install Rust from https://rustup.rs/ and re-run this script."
    }
} else {
    Write-Host "[1/4] Rust/Cargo detected: $(cargo --version)" -ForegroundColor Green
}

# 2. Ensure GNU toolchain (or MSVC) is ready
$hasCl = Get-Command cl -ErrorAction SilentlyContinue
$hasGcc = Get-Command gcc -ErrorAction SilentlyContinue
if (-not $hasCl -and -not $hasGcc) {
    Write-Host "[2/4] No C linker found. Installing MSYS2 MinGW-w64 (GNU toolchain)..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id MSYS2.MSYS2 -e --accept-package-agreements --accept-source-agreements
        Write-Host "Installed MSYS2. Adding UCRT64 bin to PATH if present..." -ForegroundColor Yellow
        if (Test-Path "C:\msys64\ucrt64\bin") {
            $env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
        }
    }
    rustup toolchain install stable-x86_64-pc-windows-gnu
    rustup default stable-x86_64-pc-windows-gnu
} else {
    Write-Host "[2/4] Native C/C++ linker detected." -ForegroundColor Green
}

# 3. Open Windows Firewall for Elastic Mesh UDP Port 42099 (APIPA + Wi-Fi)
Write-Host "[3/4] Configuring Windows Firewall rule for ISDC Mesh UDP 42099..." -ForegroundColor Cyan
try {
    $ruleName = "ISDC-GCS Elastic Mesh UDP 42099"
    if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol UDP -LocalPort 42099 -Action Allow -Profile Any | Out-Null
        Write-Host "      Firewall rule added." -ForegroundColor Green
    } else {
        Write-Host "      Firewall rule already exists." -ForegroundColor Green
    }
} catch {
    Write-Warning "Could not add firewall rule automatically (run as Administrator if two laptops cannot see each other over Ethernet/Wi-Fi)."
}

# 4. Build Release Binary
Write-Host "[4/4] Building isdc-gcs.exe (release, optimized)..." -ForegroundColor Cyan
cargo build --release --bin isdc-gcs

Write-Host ""
Write-Host "Setup complete! Double-click 'start-gcs.bat' or run '.\start-gcs.ps1 -Simulate' to launch." -ForegroundColor Green
