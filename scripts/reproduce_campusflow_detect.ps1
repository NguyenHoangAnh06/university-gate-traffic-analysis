[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Yolo26m,
    [Parameter(Mandatory = $true)][string]$Yolo26x,
    [string]$OutputDir = 'reports/reproduce_detect',
    [switch]$FinalOnly
)

$ErrorActionPreference = 'Stop'
$Python = (Get-Command $Python -CommandType Application).Source
$Yolo26m = (Resolve-Path -LiteralPath $Yolo26m).Path
$Yolo26x = (Resolve-Path -LiteralPath $Yolo26x).Path
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $cfgPath = 'configs/detect_a0.json'
    $baseCfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
    $v2Path = 'reports/finetune_bdd_pilot/micro_f1/v2/campusflow_context_run/frozen_config.json'
    $v2Cfg = Get-Content -LiteralPath $v2Path -Raw | ConvertFrom-Json
    if ((Get-FileHash -LiteralPath $Yolo26m).Hash -ne $baseCfg.weights_sha256 -or
        (Get-FileHash -LiteralPath $Yolo26x).Hash -ne $v2Cfg.weights_sha256) {
        throw 'YOLO checkpoints do not match the frozen CampusFlow hashes.'
    }
    if (Test-Path -LiteralPath $OutputDir) {
        throw "Choose a new output directory: $OutputDir"
    }
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    $runRoot = (Resolve-Path -LiteralPath $OutputDir).Path
    $statusFile = Join-Path $runRoot 'PROGRESS.md'

    function Invoke-Stage([string]$Name, [string[]]$CommandArgs) {
        $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'
        $log = Join-Path $runRoot "$Name.log"
        Set-Content -LiteralPath $statusFile -Encoding UTF8 -Value @(
            '# CampusFlow reproduction', '', "Running $Name at $stamp", '', "[Output]($Name.log)"
        )
        & $Python -u @CommandArgs > $log
        if ($LASTEXITCODE -ne 0) {
            Add-Content -LiteralPath $statusFile "Failed $Name with exit code $LASTEXITCODE"
            throw "Stage $Name failed. See $log"
        }
        Add-Content -LiteralPath $statusFile "Completed $Name"
    }

    Invoke-Stage 'verify-inputs' @('scripts/inventory_campusflow_test.py', '--verify')
    $entry = 'scripts/evaluate_d1_micro_f1_campusflow.py'
    $common = @($entry, '--batch', '4')
    $x = $common + @('--checkpoint', $Yolo26x, '--full-imgsz', '1536')
    $merge = @('--final-nms-iou', '.55')
    $source = @('--source-confidence', '.10', '.50')
    if (-not $FinalOnly) {
        $baseCfg.weights = $Yolo26m
        $a0Config = Join-Path $runRoot 'a0.config.json'
        [IO.File]::WriteAllText($a0Config, ($baseCfg | ConvertTo-Json -Depth 8))
        $a0Dir = Join-Path $runRoot 'a0'
        Invoke-Stage 'a0' @('scripts/predict_frozen_campusflow.py', $a0Config, '--output-dir', $a0Dir)
        Invoke-Stage 'd1_960' @('scripts/pilot_d1_far_crops.py', '--full', '--config', $a0Config,
                                '--base-dir', $a0Dir, '--output-dir', (Join-Path $runRoot 'd1_960'))
        Invoke-Stage 'd1_1280' ($common + @('--checkpoint', $Yolo26m, '--full-imgsz', '1280',
                                           '--output-dir', (Join-Path $runRoot 'd1_1280')))
        Invoke-Stage 'yolo26x_1536' ($x + @('--output-dir', (Join-Path $runRoot 'yolo26x_1536')))
        Invoke-Stage 'final_nms' ($x + $merge + @('--output-dir', (Join-Path $runRoot 'final_nms')))
        Invoke-Stage 'source_thresholds' ($x + $merge + $source +
                                          @('--output-dir', (Join-Path $runRoot 'source_thresholds')))
    }
    $v2Dir = Join-Path $runRoot 'v2'
    Invoke-Stage 'v2' ($x + $merge + $source + @('--v2-context', '--output-dir', $v2Dir))
    Invoke-Stage 'detect_final' @('scripts/apply_campusflow_detect_final.py', $v2Dir,
                                 (Join-Path $runRoot 'detect_final'))
    Write-Output "Final metrics: $(Join-Path $runRoot 'detect_final/results.json')"
}
finally {
    Pop-Location
}
