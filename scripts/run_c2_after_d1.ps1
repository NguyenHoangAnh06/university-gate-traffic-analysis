param([Parameter(Mandatory=$true)][int]$RankedProcessId,
      [Parameter(Mandatory=$true)][int]$BddProcessId)

$ErrorActionPreference = 'Stop'
$python = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/yolo_baseline_venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
foreach ($processId in @($RankedProcessId,$BddProcessId)) {
    while (Get-Process -Id $processId -ErrorAction SilentlyContinue) {
        Wait-Process -Id $processId -Timeout 45 -ErrorAction SilentlyContinue
    }
}
& $python -u (Join-Path $PSScriptRoot 'run_c2_bdd_pair.py')
exit $LASTEXITCODE
