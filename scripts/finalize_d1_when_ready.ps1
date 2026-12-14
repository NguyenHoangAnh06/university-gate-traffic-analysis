param([Parameter(Mandatory=$true)][int]$RankedProcessId)

$ErrorActionPreference = 'Stop'
$python = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/yolo_baseline_venv/Scripts/python.exe'
$output = Join-Path (Split-Path $PSScriptRoot) 'reports/finetune_bdd_pilot/d1_far_crop_all11/ranked'
$env:PYTHONUTF8 = '1'

function Write-Status([string]$Message) {
    $now = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(7)).ToString('yyyy-MM-dd HH:mm:ss zzz')
    $temp = Join-Path $output 'FINALIZE_PROGRESS.tmp'
    $doc = "# D1 · Đối chiếu và tổng hợp AP`n`n$Message · $now`n`n[Tiến độ AP](D1_PROGRESS.md) · [Log tổng hợp](finalize_stdout.log) · [Log lỗi](finalize_stderr.log)"
    [IO.File]::WriteAllText($temp, $doc)
    $target = Join-Path $output 'FINALIZE_PROGRESS.md'
    if ([IO.File]::Exists($target)) {
        [IO.File]::Replace($temp, $target, (Join-Path $output 'FINALIZE_PROGRESS.bak'))
    } else {
        [IO.File]::Move($temp, $target)
    }
}

try {
    while (Get-Process -Id $RankedProcessId -ErrorAction SilentlyContinue) {
        Write-Status "Đang đợi tiến trình chấm AP $RankedProcessId"
        Wait-Process -Id $RankedProcessId -Timeout 45 -ErrorAction SilentlyContinue
    }
    Write-Status 'Đang đối chiếu 11 clip và tổng hợp AP'
    & $python -u (Join-Path $PSScriptRoot 'finalize_d1_ranked.py')
    if ($LASTEXITCODE -ne 0) { throw "Ranked D1 finalization failed with exit code $LASTEXITCODE." }
    Write-Status 'Hoàn tất · xem ap_comparison.csv và operating_point_audit.json'
} catch {
    Write-Status 'Dừng do lỗi · xem finalize_stderr.log'
    throw
}
