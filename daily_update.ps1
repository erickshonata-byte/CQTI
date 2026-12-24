# Daily CQTI update: build the dashboard from the latest daily closes, then publish it to GitHub.
# GitHub Actions does this every day at 05.00 WIB (.github/workflows/daily-dashboard.yml). This script is the
# fallback on the laptop, run by hand:
#     powershell -NoProfile -ExecutionPolicy Bypass -File daily_update.ps1            # build and push
#     powershell -NoProfile -ExecutionPolicy Bypass -File daily_update.ps1 -NoPush    # build only
# It commits only files the build writes: the dashboard and preview pages, the start page and the append-only ledgers.
# Other work in the folder is never committed. Nothing here trades or touches a broker.
param([switch]$NoPush)

$ErrorActionPreference = 'Stop'
$Repo = $PSScriptRoot
$Py = Join-Path $Repo '.venv\Scripts\python.exe'
$Logs = Join-Path $Repo 'reports\logs'
New-Item -ItemType Directory -Force $Logs | Out-Null
$Log = Join-Path $Logs ("daily_{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))
$Publish = @('reports/dashboard', 'reports/preview', 'index.html',
             'research/forecasting/forecasts.jsonl', 'research/forecasting/outcomes.jsonl',
             'research/market_reports/forecasts.jsonl', 'research/theses/history.jsonl',
             'research/implied/ledger.jsonl', 'research/implied/outcomes.jsonl', 'research/premia/ledger.jsonl')

function Write-Log([string]$Text) {
    $line = "{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $Text
    Add-Content -Path $Log -Value $line -Encoding utf8
}

function Invoke-Logged([string]$Exe, [string[]]$ArgList) {
    # Native programs write progress to stderr; keep it in the log without treating it as a failure.
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = & $Exe @ArgList 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    if ($out) { Add-Content -Path $Log -Value $out -Encoding utf8 }
    $ErrorActionPreference = $old
    return $code
}

Set-Location $Repo
$env:PYTHONIOENCODING = 'utf8'
Write-Log "start, repo $Repo"
try {
    if (Test-Path (Join-Path $Repo '.git\index.lock')) { throw 'git is busy (index.lock exists); nothing done' }
    if (-not (Test-Path $Py)) { throw "Python not found at $Py" }

    if (-not $NoPush) {
        $null = Invoke-Logged 'git' @('checkout', '--', 'reports/preview')      # generated again below; a changed copy would block the pull
        $code = Invoke-Logged 'git' @('pull', '--rebase', 'origin', 'master')   # GitHub adds a commit every day
        if ($code -ne 0) { throw "git pull failed with exit code $code; nothing built" }
    }
    $code = Invoke-Logged $Py @('-W', 'ignore', 'run_cqti.py', 'dashboard')
    if ($code -ne 0) { throw "dashboard build failed with exit code $code" }
    Write-Log 'dashboard built'
    $code = Invoke-Logged $Py @('-W', 'ignore', 'run_cqti.py', 'preview')
    if ($code -ne 0) { Write-Log "preview failed with exit code $code; the dashboard is published without a new one" }

    if ($NoPush) { Write-Log 'NoPush: not committed'; exit 0 }
    $branch = git rev-parse --abbrev-ref HEAD
    if ($branch -ne 'master') { throw "on branch '$branch', not master; built but not committed" }

    $Publish = @($Publish | Where-Object { Test-Path (Join-Path $Repo $_) })   # a ledger appears only after its first row
    $null = Invoke-Logged 'git' (@('add', '--') + $Publish)
    $changed = git diff --cached --name-only -- @Publish
    if (-not $changed) { Write-Log 'nothing new to publish'; exit 0 }
    $msg = "Daily dashboard {0:yyyy-MM-dd}" -f (Get-Date)
    $code = Invoke-Logged 'git' (@('commit', '-m', $msg, '--') + $Publish)
    if ($code -ne 0) { throw "git commit failed with exit code $code" }
    Write-Log "committed: $msg"

    $code = Invoke-Logged 'git' @('push', 'origin', 'master')
    if ($code -ne 0) { throw "git push failed with exit code $code; the commit stays local and goes out with the next push" }
    Write-Log 'pushed to GitHub'
    exit 0
}
catch {
    Write-Log "FAILED: $($_.Exception.Message)"
    exit 1
}
