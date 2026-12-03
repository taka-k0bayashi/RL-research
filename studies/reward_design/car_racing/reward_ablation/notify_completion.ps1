param(
    [string]$RunDirectory = (Join-Path $PSScriptRoot '../../../../runs/car-racing-phase1'),
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$notifyRun = (Resolve-Path -LiteralPath $RunDirectory).Path
$notifyReportPath = Join-Path $PSScriptRoot 'RESULTS.md'
$notifyManifestPath = Join-Path $PSScriptRoot 'data/manifest.json'
$notifyReceiptPath = Join-Path $notifyRun 'completion-notification.json'

function Get-CompletedReport {
    $comparisonPath = Join-Path $notifyRun 'comparison.json'
    if (-not (Test-Path -LiteralPath $comparisonPath)) { return $null }
    # The trainer writes these files while running. Retry incomplete reads.
    try {
        $comparison = Get-Content -LiteralPath $comparisonPath -Raw | ConvertFrom-Json
        if (-not $comparison.complete) { return $null }
        if (-not (Test-Path -LiteralPath $notifyReportPath)) { return $null }
        if (-not (Test-Path -LiteralPath $notifyManifestPath)) { return $null }
        $manifest = Get-Content -LiteralPath $notifyManifestPath -Raw | ConvertFrom-Json
        if (-not $manifest.complete) { return $null }
        return $comparison
    } catch { return $null }
}

if ($CheckOnly) {
    $ready = $null -ne (Get-CompletedReport)
    [pscustomobject]@{ Run = $notifyRun; ReportReady = $ready; Report = $notifyReportPath }
    exit 0
}

# A held file handle prevents duplicate watcher instances, including after a restart.
$notifyLockPath = Join-Path $notifyRun '.completion-notifier.lock'
try {
    $notifyLock = [System.IO.File]::Open(
        $notifyLockPath, [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None
    )
} catch {
    Write-Output 'A completion notifier is already running.'
    exit 0
}

try {
    if (Test-Path -LiteralPath $notifyReceiptPath) {
        $previous = Get-Content -LiteralPath $notifyReceiptPath -Raw | ConvertFrom-Json
        if ($previous.displayed) {
            Write-Output 'Completion notification was already displayed.'
            exit 0
        }
    }
    Write-Output "Watching completion and report generation: $notifyRun"
    while ($true) {
        $notifyComparison = Get-CompletedReport
        if ($null -ne $notifyComparison) { break }
        Start-Sleep -Seconds 30
    }
    $notifyLines = @('CarRacing 報酬項の切り分け：全実験と研究報告の生成が完了しました。', '')
    foreach ($method in @('A', 'B', 'E', 'F')) {
        $row = $notifyComparison.methods | Where-Object { $_.method -eq $method }
        if ($null -ne $row) {
            $notifyLines += '{0}: 前進距離 {1:F3}、停止率 {2:F1}%（{3} seed）' -f (
                $method, $row.progress_mean, (100 * $row.stationary_rate_mean), $row.completed_seeds
            )
        }
    }
    $notifyLines += @('', "研究報告：$notifyReportPath")
    $notifyText = $notifyLines -join [Environment]::NewLine
    $notifySummaryPath = Join-Path $notifyRun 'completion-summary.txt'
    Set-Content -LiteralPath $notifySummaryPath -Value $notifyText -Encoding utf8
    Write-Output $notifyText
    $notifyShell = New-Object -ComObject WScript.Shell
    # The requested completion message appears once on this Windows desktop.
    $notifyPopupResult = $notifyShell.Popup($notifyText, 60, 'CarRacing 実験完了', 64)
    [pscustomobject]@{
        displayed = $true
        time = (Get-Date).ToString('o')
        report = $notifyReportPath
        summary = $notifySummaryPath
        popup_result = $notifyPopupResult
    } | ConvertTo-Json | Set-Content -LiteralPath $notifyReceiptPath -Encoding utf8
    Write-Output 'Completion notification displayed.'
} finally {
    $notifyLock.Dispose()
}
