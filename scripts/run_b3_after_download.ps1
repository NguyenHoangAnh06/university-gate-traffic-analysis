param([Parameter(Mandatory=$true)][int]$DownloadProcessId)

$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot) 'reports/finetune_bdd_pilot/b3_rlivit'
$python = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/yolo_baseline_venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'

function Write-Status([string]$Message) {
    $now = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(7)).ToString('dd/MM/yyyy HH:mm:ss zzz')
    $lines = @('# B3 · Từ tải dữ liệu đến train', '', "$Message · $now", '',
        '[Tiến độ tải](B3_PROGRESS.md) · [Tiến độ train](TRAIN_PROGRESS.md) · [Log chạy](train_stdout.log) · [Log lỗi](train_stderr.log)')
    $target = Join-Path $root 'PIPELINE_PROGRESS.md'
    $temp = "$target.tmp"
    [IO.File]::WriteAllLines($temp,$lines)
    if ([IO.File]::Exists($target)) {
        [IO.File]::Replace($temp,$target,"$target.bak")
    } else {
        [IO.File]::Move($temp,$target)
    }
}

try {
    while (Get-Process -Id $DownloadProcessId -ErrorAction SilentlyContinue) {
        Write-Status 'Đang đợi tải và xác minh archive'
        Wait-Process -Id $DownloadProcessId -Timeout 45 -ErrorAction SilentlyContinue
    }
    $inventory = Join-Path $root 'inventory.json'
    $archive = Join-Path $env:LOCALAPPDATA 'CampusFlowMOT/rlivit/R-LiViT_RGB-T.zip'
    if (!(Test-Path -LiteralPath $archive) -or !(Test-Path -LiteralPath $inventory)) {
        throw 'Missing checksum-verified R-LiViT archive or completed inventory.'
    }
    $verified = Get-Content -LiteralPath $inventory -Raw | ConvertFrom-Json
    if ($verified.archive_md5 -ne '88e3db20698705017e4f06e4bbb2dde6' -or $verified.frames -ne 2400) {
        throw 'Unexpected R-LiViT inventory.'
    }
    Write-Status 'Đang tạo bộ train/dev sau khi rà nhãn RGB'
    & $python -u (Join-Path $PSScriptRoot 'materialize_b3_rlivit_mix.py') --exclude-frames (Join-Path $root 'targeted_audit/exclude_train_rgb.txt')
    if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed with exit code $LASTEXITCODE." }
    Write-Status 'Đang train và chấm B3 · xem TRAIN_PROGRESS.md'
    & $python -u (Join-Path $PSScriptRoot 'run_b3_rlivit.py')
    if ($LASTEXITCODE -ne 0) { throw "B3 run failed with exit code $LASTEXITCODE." }
    Write-Status 'Hoàn tất B3 · xem training/dev_comparison.json'
} catch {
    Write-Status 'Dừng do lỗi · xem train_stderr.log'
    throw
}
