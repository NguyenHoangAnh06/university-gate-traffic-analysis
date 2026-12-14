param([Parameter(Mandatory=$true)][int]$RankedProcessId)

$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot) 'reports/finetune_bdd_pilot'
$ranked = Join-Path $root 'd1_far_crop_all11/ranked'
$out = Join-Path $root 'd1_bdd_dark_external'
$python = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/yolo_baseline_venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'

# Once ranked AP begins, its GPU inference has finished and only CPU scoring remains.
while (Get-Process -Id $RankedProcessId -ErrorAction SilentlyContinue) {
    if (Select-String -LiteralPath (Join-Path $ranked 'stdout.log') -Pattern 'all 21927$' -Quiet) {
        break
    }
    Start-Sleep -Seconds 15
}
& $python -u (Join-Path $PSScriptRoot 'score_d1_bdd_dark.py')
exit $LASTEXITCODE
