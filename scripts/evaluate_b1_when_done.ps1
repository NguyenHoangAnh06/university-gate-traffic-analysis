$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$out = Join-Path $project 'reports/finetune_bdd_pilot'
$trainPid = [int](Get-Content -LiteralPath (Join-Path $out 'b1.pid'))
$trainer = Get-Process -Id $trainPid -ErrorAction SilentlyContinue
if ($trainer) { $trainer.WaitForExit() }
$rows = @(Import-Csv -LiteralPath (Join-Path $out 'b1/results.csv'))
if ($rows.Count -ne 20) { throw "Expected 20 completed B1 epochs, got $($rows.Count)" }
$checkpoint = Join-Path $out 'b1/weights/best.pt'
if (!(Test-Path -LiteralPath $checkpoint -PathType Leaf)) { throw 'Missing B1 best.pt' }
$py = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/yolo_baseline_venv/Scripts/python.exe'
& $py -u (Join-Path $PSScriptRoot 'run_bdd_finetune_pilot.py') eval_b1
exit $LASTEXITCODE
