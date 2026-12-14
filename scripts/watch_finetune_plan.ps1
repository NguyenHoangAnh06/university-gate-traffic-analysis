param([ValidateRange(10,300)][int]$RefreshSeconds = 30)

$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot) 'reports/finetune_bdd_pilot'
$target = Join-Path $root 'PLAN_PROGRESS.md'
$jobs = @(
    @{Name='B3 · CampusFlow thăm dò'; Folder='b3_rlivit/campusflow_exploratory'; PidFile='process.pid'; Log='PROGRESS.md'; ErrorLog='stderr.log'; Output='../../CAMPUSFLOW_COMPARISON.md'; ClipLog='stdout.log'},
    @{Name='B3 · BDD và R-LiViT'; Folder='b3_rlivit'; PidFile='train_queue.pid'; Log='TRAIN_PROGRESS.md'; ErrorLog='resume_stderr.log'; Output='training/dev_comparison.json'; BatchLog='resume_stdout.log'},
    @{Name='D1 · CampusFlow'; Folder='d1_far_crop_all11/ranked'; PidFile='process.pid'; Log='D1_PROGRESS.md'; ErrorLog='stderr.log'; Output='ap_dark.json'},
    @{Name='D1 · Bảng AP'; Folder='d1_far_crop_all11/ranked'; PidFile='finalize.pid'; Log='FINALIZE_PROGRESS.md'; ErrorLog='finalize_stderr.log'; Output='ap_comparison.csv'},
    @{Name='D1 · BDD tối'; Folder='d1_bdd_dark_external'; PidFile='process.pid'; Log='D1_PROGRESS.md'; ErrorLog='stderr.log'; Output='matched_precision.json'},
    @{Name='C2 · BDD và MIO-TCD'; Folder='c2_bdd_exploratory'; PidFile='process.pid'; Log='C2_PROGRESS.md'; ErrorLog='stderr.log'; Output='mio_tcd_comparison.json'},
    @{Name='C1 · BDD 640 / 960'; Folder='c1_b1_exploratory'; PidFile='../c1_b1_exploratory_logs/process.pid'; Log='C1_PROGRESS.md'; ErrorLog='../c1_b1_exploratory_logs/stderr.log'; Output='eval_960_960.json'}
)

do {
    $now = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(7)).ToString('dd/MM/yyyy HH:mm:ss zzz')
    $lines = @("# Tiến độ fine-tune CampusFlow", "", "Cập nhật $now. Tự làm mới mỗi $RefreshSeconds giây khi còn tiến trình.", "")
    $active = $false
    foreach ($job in $jobs) {
        $dir = Join-Path $root $job.Folder
        $pidPath = Join-Path $dir $job.PidFile
        $processId = if (Test-Path -LiteralPath $pidPath) { [int](Get-Content -LiteralPath $pidPath) } else { 0 }
        $process = if ($processId) { Get-Process -Id $processId -ErrorAction SilentlyContinue }
        $log = Join-Path $dir $job.Log
        $status = @()
        if (Test-Path -LiteralPath $log) {
            try {
                $status = @(Get-Content -LiteralPath $log -Encoding UTF8 |
                    Where-Object { $_.Trim() -and $_ -notmatch '^#|^\[' })
            } catch [IO.IOException] {}
        }
        $output = Join-Path $dir $job.Output
        $finished = ($status -match 'Hoàn tất') -and (Test-Path -LiteralPath $output)
        if ($process) { $active = $true }
        if ($job.ClipLog) {
            $clips = @(Get-Content -LiteralPath (Join-Path $dir $job.ClipLog) |
                Where-Object { $_ -match '^b3_960_exploratory \S+ \d+$' })
            $frames = 0
            foreach ($clip in $clips) { $frames += [int]($clip.Split(' ')[-1]) }
            $status += "$($clips.Count)/11 clip · $frames/21927 frame đã ghi xong theo clip"
        }
        if ($process -and $job.BatchLog -and ($status -match 'train B3|khởi tạo B3')) {
            $batchLog = Join-Path $dir $job.BatchLog
            if (Test-Path -LiteralPath $batchLog) {
                $batchLine = Get-Content -LiteralPath $batchLog -Tail 6 -ErrorAction SilentlyContinue |
                    Where-Object { $_ -match '^\S*\s+\d+/20\s+\S+G.*:\s+\d+%' } | Select-Object -Last 1
                if ($batchLine -match '(\d+)/20\s+\S+G.*:\s+(\d+)%.*?\s(\d+)/(\d+)\s') {
                    $status += "Epoch $($Matches[1])/20 · $($Matches[3])/$($Matches[4]) batch ($($Matches[2])%)"
                }
            }
        }
        if ($job.BatchLog) {
            $metricsPath = Join-Path $dir 'training/fit/results.csv'
            if (Test-Path -LiteralPath $metricsPath) {
                try {
                    $last = Import-Csv -LiteralPath $metricsPath | Where-Object { $_.'metrics/mAP50-95(B)' } | Select-Object -Last 1
                    if ($last) {
                        $ap = [double]::Parse($last.'metrics/mAP50-95(B)', [Globalization.CultureInfo]::InvariantCulture)
                        $status += ('Validation BDD epoch {0} · mAP50–95 {1:P2}' -f $last.epoch,$ap)
                    }
                } catch [IO.IOException] {}
            }
        }
        if (!$process -and !$finished) { $status += 'Tiến trình đã dừng. Kiểm tra log và file đầu ra.' }
        $lines += "## $($job.Name)", "", ($status -join ' · '), ""
        $links = "[Tiến độ]($($job.Folder)/$($job.Log)) · [Log lỗi]($($job.Folder)/$($job.ErrorLog))"
        if ($finished) { $links += " · [Kết quả]($($job.Folder)/$($job.Output))" }
        $lines += $links, ""
    }
    $lines += '## Các điều kiện còn mở', '',
        '- B3 dùng BDD100K và R-LiViT RGB. Chấm trên camera R-LiViT giữ riêng trước khi quyết định bước tiếp theo. [Pipeline B3](b3_rlivit/PIPELINE_PROGRESS.md)',
        '- C1 và C2 thăm dò trên BDD đã xong. Các lượt trên nhánh dữ liệu thắng phụ thuộc vào kết quả dev. [Ma trận còn lại](remaining_training_matrix.md)', ''
    $temp = "$target.tmp"
    [IO.File]::WriteAllLines($temp,$lines)
    try {
        if ([IO.File]::Exists($target)) {
            [IO.File]::Replace($temp,$target,"$target.bak")
        } else {
            [IO.File]::Move($temp,$target)
        }
    } catch [IO.IOException] {
        Write-Warning 'Progress file is temporarily in use; will retry on the next update.'
    }
    if ($active) { Start-Sleep -Seconds $RefreshSeconds }
} while ($active)
