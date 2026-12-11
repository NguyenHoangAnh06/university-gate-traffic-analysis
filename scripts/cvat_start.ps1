$ErrorActionPreference = "Stop"

$cvatRoot = Join-Path $env:LOCALAPPDATA "CampusFlow-CVAT"
$dockerDesktop = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"

$processor = Get-CimInstance Win32_Processor | Select-Object -First 1
$hypervisorPresent = (Get-CimInstance Win32_ComputerSystem).HypervisorPresent
if (-not $processor.VirtualizationFirmwareEnabled -and -not $hypervisorPresent) {
    throw "Intel VT-x is still disabled in firmware. Enable Intel Virtualization Technology/VT-x in BIOS, save, restart Windows, then run this script again."
}

if (-not (Test-Path -LiteralPath (Join-Path $cvatRoot "docker-compose.yml"))) {
    throw "CVAT checkout not found at $cvatRoot"
}
if (-not (Test-Path -LiteralPath $dockerDesktop)) {
    throw "Docker Desktop was not found at $dockerDesktop"
}

$dockerCommand = Get-Command docker -ErrorAction Stop
if (-not (Get-Process -Name "Docker Desktop" -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $dockerDesktop -WindowStyle Hidden
}

Write-Host "Waiting for Docker Desktop's Linux engine..."
$engineReady = $false
for ($attempt = 0; $attempt -lt 90; $attempt++) {
    & $dockerCommand.Source info *> $null
    if ($LASTEXITCODE -eq 0) {
        $engineReady = $true
        break
    }
    Start-Sleep -Seconds 2
}
if (-not $engineReady) {
    throw "Docker engine did not become ready. Open Docker Desktop, enable WSL 2 engine/integration if prompted, then rerun this script."
}

Push-Location $cvatRoot
try {
    & $dockerCommand.Source compose up -d
    if ($LASTEXITCODE -ne 0) {
        throw "CVAT compose startup failed with exit code $LASTEXITCODE"
    }
    & $dockerCommand.Source compose ps
    if ($LASTEXITCODE -ne 0) {
        throw "Could not read CVAT container status"
    }
} finally {
    Pop-Location
}

Write-Host "CVAT services are starting at http://localhost:8080"
Write-Host "Create the local administrator once, then run scripts/cvat_setup_pilot.py from the annotation Python environment."

