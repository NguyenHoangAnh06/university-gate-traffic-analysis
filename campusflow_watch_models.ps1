param(
    [Parameter(Mandatory = $true)][int]$PreviousWorkerId,
    [Parameter(Mandatory = $true)][string]$AfterVideo
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = (Resolve-Path 'outputs/campusflow_pretrained_pipeline').Path
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$models = [ordered]@{ M05 = 'Faster R-CNN'; M04 = 'FCOS'; M03 = 'RetinaNet' }
$progress = Join-Path $root 'watch_models.log'

function Show-Report([string]$ModelName, [string]$ReportPath) {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $icon = New-Object System.Windows.Forms.NotifyIcon
    $icon.Icon = [System.Drawing.SystemIcons]::Information
    $icon.Text = 'CampusFlow benchmark'
    $icon.Visible = $true
    $icon.BalloonTipTitle = "$ModelName benchmark complete"
    $icon.BalloonTipText = '21,927 frames scored. Click to open the report.'
    $icon.add_BalloonTipClicked({ Invoke-Item -LiteralPath $ReportPath })
    try {
        $icon.ShowBalloonTip(15000)
        $until = (Get-Date).AddSeconds(20)
        while ((Get-Date) -lt $until) {
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Milliseconds 200
        }
    }
    finally { $icon.Dispose() }
}

function Start-Benchmark([string]$LogSuffix) {
    $entry = '"import campusflow_pretrained_pipeline as run; run.MODELS = run.MODELS[:3]; run.main()"'
    $worker = Start-Process -FilePath $python -ArgumentList '-u','-c',$entry `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "$LogSuffix.log") `
        -RedirectStandardError (Join-Path $root "${LogSuffix}_errors.log") -PassThru
    $worker.Id | Set-Content (Join-Path $root 'pid.txt')
    return $worker
}

Add-Content $progress "Waiting for Faster R-CNN to commit $AfterVideo before removing SSD300 from the queue."
$previous = Get-CimInstance Win32_Process -Filter "ProcessId = $PreviousWorkerId"
if ($previous -and $previous.CommandLine -notmatch ' -u campusflow_pretrained_pipeline\.py$') {
    throw "The previous worker ID $PreviousWorkerId does not identify the expected benchmark."
}
$previousProcess = Get-Process -Id $PreviousWorkerId -ErrorAction SilentlyContinue
while ($previousProcess -and -not $previousProcess.HasExited) {
    $saved = Get-Content (Join-Path $root 'M05.json') -Raw | ConvertFrom-Json
    if ($saved.videos.PSObject.Properties.Name -contains $AfterVideo) {
        Stop-Process -InputObject $previousProcess
        Wait-Process -InputObject $previousProcess -ErrorAction SilentlyContinue
        break
    }
    Start-Sleep -Seconds 2
}

$worker = Start-Benchmark 'three_models'
Add-Content $progress "Resumed Faster R-CNN -> FCOS -> RetinaNet as process $($worker.Id)."
$retried = $false
while ($true) {
    foreach ($id in $models.Keys) {
        $file = Join-Path $root "${id}_report.txt"
        if ((Test-Path -LiteralPath $file) -or -not (Test-Path -LiteralPath (Join-Path $root "$id.json"))) {
            continue
        }
        & $python campusflow_completion_report.py $root --model $id
        if ($LASTEXITCODE -eq 0) {
            Add-Content $progress "Published $($models[$id]) report."
            try { Show-Report $models[$id] $file }
            catch { Add-Content $progress "Windows notification failed: $_" }
        }
    }
    if (@($models.Keys | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root "${_}_report.txt")) }).Count -eq 0) {
        & $python campusflow_completion_report.py $root --model M05 --model M04 --model M03
        if ($LASTEXITCODE -ne 0) { throw 'The three-model consolidated report could not be generated.' }
        break
    }
    if ($worker.HasExited) {
        if ($retried) { throw 'The three-model benchmark stopped twice before completion.' }
        $retried = $true
        $worker = Start-Benchmark 'three_models_retry'
        Add-Content $progress "Benchmark resumed after an interruption as process $($worker.Id)."
    }
    Start-Sleep -Seconds 20
}
