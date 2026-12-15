# Mfaza Investment - daily runner for Windows.
# Pulls the latest scripts from GitHub (public repo, no Git needed) and runs them on this PC,
# so market data comes from this PC's own internet connection.
#
# Usage (from any shell):
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File run_daily.ps1 -Job rebound
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File run_daily.ps1 -Job hmm
#
# Results:
#   rebound -> out\index.html, out\summary.txt, out\report.json   (price cache in data\)
#   hmm     -> out_hmm\briefing.txt                               (needs FRED_API_KEY set on this PC)
#   status\<job>.running while it runs; status\<job>.done when finished:
#     line 1 = exit code, line 2 = message, line 3 = log file
#   Exit codes: 0 ok | 2 market data unavailable | 3 Python/setup problem | 4 script missing from GitHub | other = script error

param(
    [ValidateSet('rebound', 'hmm')][string]$Job = 'rebound',
    [string]$Repo = 'jaybejjani/mfaza-hmm',
    [string]$Branch = 'main'
)

# Native tools (pip, python) write warnings to stderr; keep going and check exit codes instead.
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Root = $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path (Join-Path $Root 'logs'), (Join-Path $Root 'status') | Out-Null
$stamp   = Get-Date -Format 'yyyy-MM-dd_HHmm'
$log     = Join-Path $Root "logs\${Job}_$stamp.log"
$done    = Join-Path $Root "status\$Job.done"
$running = Join-Path $Root "status\$Job.running"
Remove-Item $done -ErrorAction SilentlyContinue
Set-Content -Path $running -Value (Get-Date -Format o) -Encoding UTF8

function Log([string]$m) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $m
    Add-Content -Path $log -Value $line -Encoding UTF8
    Write-Output $line
}

function Finish([int]$code, [string]$msg) {
    Log "EXIT $code - $msg"
    Set-Content -Path $done -Value @("$code", $msg, $log) -Encoding UTF8
    Remove-Item $running -ErrorAction SilentlyContinue
    exit $code
}

Log "job=$Job repo=$Repo branch=$Branch folder=$Root"

# 1. Pull the latest files from GitHub ------------------------------------------------------
$raw = "https://raw.githubusercontent.com/$Repo/$Branch"
$script = if ($Job -eq 'rebound') { 'rebound_engine.py' } else { 'hmm_regime.py' }
foreach ($f in @('run_daily.ps1', 'requirements.txt', $script)) {
    $dest = Join-Path $Root $f
    try {
        Invoke-WebRequest -UseBasicParsing -ErrorAction Stop -Uri "$raw/${f}?nocache=$(Get-Random)" -OutFile "$dest.new"
        Move-Item -Force "$dest.new" $dest
        Log "pulled $f from GitHub"
    } catch {
        Remove-Item "$dest.new" -ErrorAction SilentlyContinue
        if ($f -eq $script -and -not (Test-Path $dest)) {
            Finish 4 "$f is not in github.com/$Repo ($Branch) yet: $($_.Exception.Message)"
        }
        Log "could not pull $f ($($_.Exception.Message)); using the copy already on this PC"
    }
}

# 2. Find Python 3.9+ ---------------------------------------------------------------------
$base = $null
foreach ($c in @(@{ exe = 'py'; args = @('-3') }, @{ exe = 'python'; args = @() })) {
    try {
        $v = & $c.exe ($c.args + '--version') 2>&1
        if ($LASTEXITCODE -eq 0 -and "$v" -match 'Python 3\.(\d+)' -and [int]$Matches[1] -ge 9) {
            $base = $c; Log "found $v via '$($c.exe)'"; break
        }
    } catch { }
}
if (-not $base) {
    Finish 3 'Python 3.9 or newer was not found on this PC. Install it from python.org (tick "Add python.exe to PATH"), then rerun.'
}

# 3. Private virtual environment in this folder (leaves the PC's own Python untouched) ----
$venvPy = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
    Log 'creating virtual environment .venv'
    & $base.exe ($base.args + @('-m', 'venv', (Join-Path $Root '.venv'))) 2>&1 | ForEach-Object { Log "$_" }
    if (-not (Test-Path $venvPy)) { Finish 3 'could not create the Python virtual environment' }
}
Log 'installing / updating packages'
& $venvPy -m pip install -q --disable-pip-version-check -U -r (Join-Path $Root 'requirements.txt') 2>&1 | ForEach-Object { Log "$_" }
if ($LASTEXITCODE -ne 0) { Finish 3 'pip install failed - see log' }

# 4. Run ----------------------------------------------------------------------------------
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
if ($Job -eq 'rebound') {
    Log 'running rebound_engine.py (first run downloads full history: 20-40 min; later runs use the cache in data\)'
    & $venvPy (Join-Path $Root 'rebound_engine.py') --out (Join-Path $Root 'out') --cache (Join-Path $Root 'data') 2>&1 |
        ForEach-Object { Log "$_" }
    $code = $LASTEXITCODE
} else {
    $outDir = Join-Path $Root 'out_hmm'
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    $brief = Join-Path $outDir 'briefing.txt'
    Remove-Item $brief -ErrorAction SilentlyContinue
    if (-not $env:FRED_API_KEY) { Log 'note: FRED_API_KEY is not set on this PC; the script will use its FORWARD_VIEWS fallback' }
    Log 'running hmm_regime.py'
    Push-Location $outDir
    & $venvPy (Join-Path $Root 'hmm_regime.py') 2>&1 | ForEach-Object {
        Log "$_"
        if ($_ -isnot [System.Management.Automation.ErrorRecord]) { Add-Content -Path $brief -Value "$_" -Encoding UTF8 }
    }
    $code = $LASTEXITCODE
    Pop-Location
}

switch ($code) {
    0       { Finish 0 'success' }
    2       { Finish 2 'market data unavailable (see log)' }
    default { Finish $code "script error, exit code $code (see log)" }
}
