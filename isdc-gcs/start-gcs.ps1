param(
    [switch]$Simulate,
    [switch]$BenchMode,
    [switch]$PhoneBridge,
    [ValidateSet("auto", "max", "eco")]
    [string]$PowerProfile = "max"
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PortableExe = Join-Path $Root "isdc-gcs.exe"
$CargoExe = Join-Path $Root "target\release\isdc-gcs.exe"
$Exe = if (Test-Path $PortableExe) { $PortableExe } else { $CargoExe }

if (-not (Test-Path $Exe)) {
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        Write-Host "Building isdc-gcs.exe locally with Cargo..." -ForegroundColor Yellow
        Push-Location $Root
        cargo build --release --bin isdc-gcs
        Pop-Location
        $Exe = $CargoExe
    } else {
        Write-Host "Rust not installed. Downloading pre-built isdc-gcs.exe from GitHub Releases..." -ForegroundColor Cyan
        $Url = "https://github.com/VedantP-Patel/isdc/releases/latest/download/isdc-gcs.exe"
        Invoke-WebRequest -Uri $Url -OutFile $PortableExe -UseBasicParsing
        $Exe = $PortableExe
    }
}

$ArgsList = @("--power-profile", $PowerProfile)
if ($Simulate) { $ArgsList += "--simulate" }
if ($BenchMode) { $ArgsList += "--bench-mode" }
if ($PhoneBridge) { $ArgsList += "--phone-bridge" }

Write-Host "Launching $Exe $($ArgsList -join ' ')" -ForegroundColor Cyan
& $Exe @ArgsList
