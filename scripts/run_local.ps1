<#
Agentic Chaos Crash Test - the local model, third run (kit v3; book Sections 3.7 and 6.8).

Run it with RUN_LOCAL.cmd in the kit folder, or:
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_local.ps1 [options]

Runs 1 and 2 (11 Dec 2026): Qwen3 4B at 4 bits was right 30 of 30 in Agents and LangGraph but
21 of 30 in CrewAI, missing T05, T07 and T09 on every seed. This run tries two fixes, both fixed
before it ran (ACCT_Book PROGRESS.md):
  Fix 2 first (the 4-bit model is already downloaded): the CrewAI wording check, CrewAI only,
     T05, T07, T09 x 3 seeds, with three wordings (default = control, restate, no-frame);
     8 of 9 right counts as fixed. If "restate" fixes it, the full qualification again with
     that wording on fresh seeds 4-6 (90 runs).
  Fix 1: the same model at 8 bits (qwen3:4b-instruct-2507-q8_0, 4.3 GB download), the full
     qualification (90 runs, CrewAI as it is, at least 24 of 30 right in each framework).
Then a summary in plain words (data\reports\kit3_summary.txt) and the results zip.

What it does, each step skipped if already done (so running it again resumes):
  1. installs uv (the Python manager) and Ollama with winget if they are missing, makes a
     Python 3.11.9 environment in .venv and installs the pinned packages (requirements.lock);
  2. runs the offline test suite (about 8 minutes);
  3. starts its own Ollama server (one request at a time, context 16,384) after closing the
     Ollama app if it is open;
  4. for each model: downloads it, makes a copy with the study's settings (num_ctx 16384 and
     the sampling of models.yaml), checks it (settings in effect, tool calls, thinking off, a
     13,000-token prompt arrives whole), points the `local` alias at it, and runs its part;
  5. stops its Ollama server, writes the summary and packs data\ into
     ACCT-local-results-<date>.zip on the Desktop.

Options:
  -Smoke          3 runs per experiment: checks the set-up, not a result
  -SkipTests      skip the offline test suite
  -SkipOllama     testing the kit only: no Ollama; runs the fake model
  -NoZip          do not make the results zip
#>
param(
    [switch]$Smoke,
    [switch]$SkipTests,
    [switch]$SkipOllama,
    [switch]$NoZip
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Data = Join-Path $Root 'data'
New-Item -ItemType Directory -Force $Data | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd-HHmm'
$Started = Get-Date
$env:PYTHONUNBUFFERED = '1'          # progress lines as they happen, not in blocks
$env:PYTHONIOENCODING = 'utf-8'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
Start-Transcript -Path (Join-Path $Data "run_local_$Stamp.log") -Append | Out-Null
$OllamaUrl = 'http://127.0.0.1:11434'
$script:Server = $null
$script:Ollama = $null

function Say($text) { Write-Host ''; Write-Host "== $text" -ForegroundColor Cyan }
function Note($text) { Write-Host "   $text" }
function Stop-OwnOllama {
    if ($script:Server) {
        Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        $script:Server = $null
    }
}
function Fail($text) {
    Write-Host ''
    Write-Host "STOPPED: $text" -ForegroundColor Red
    Write-Host "The log is in $Data. Send it to Claude, or fix the cause and run RUN_LOCAL.cmd again." -ForegroundColor Red
    Stop-OwnOllama
    Stop-Transcript | Out-Null
    exit 1
}
function Invoke-Logged {
    # Runs a program with what it prints shown here and kept in the log: the transcript of
    # Windows PowerShell 5.1 does not record what programs print straight to the window.
    # Check $LASTEXITCODE afterwards.
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments 2>&1 | ForEach-Object { Write-Host "$_" }
}
function Update-PathEnv {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}
function Find-Exe($name, $candidates) {
    $c = Get-Command $name -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in $candidates) { if (Test-Path $p) { return $p } }
    return $null
}
function Install-WithWinget($id) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Fail "winget is missing. Install 'App Installer' from the Microsoft Store, then run this again."
    }
    Note "installing $id with winget"
    winget install --id $id -e --silent --accept-source-agreements --accept-package-agreements
    Update-PathEnv
}
function Test-OllamaUp {
    try { Invoke-RestMethod -Uri "$OllamaUrl/api/version" -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

Write-Host "Agentic Chaos Crash Test - local model qualification ($Stamp)" -ForegroundColor Green
Note "kit folder: $Root"
if ($Root.Length -gt 100) {
    Fail "the kit folder path is $($Root.Length) characters long. Move the folder to C:\acct and run it from there."
}

# Keep the machine awake while this window is open (the display may still turn off).
try {
    Add-Type -Namespace Acct -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
    [void][Acct.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    Note 'sleep is blocked while this runs (keep the charger in and the lid open)'
} catch { Note 'could not block sleep; set Power > Sleep to Never while this runs' }

# -- 1. Python -------------------------------------------------------------------------------
Say '1. Python environment'
$Uv = Find-Exe 'uv' @("$env:USERPROFILE\.local\bin\uv.exe", "$env:LOCALAPPDATA\Microsoft\WinGet\Links\uv.exe")
if (-not $Uv) {
    Install-WithWinget 'astral-sh.uv'
    $Uv = Find-Exe 'uv' @("$env:USERPROFILE\.local\bin\uv.exe", "$env:LOCALAPPDATA\Microsoft\WinGet\Links\uv.exe")
    if (-not $Uv) { Fail 'uv did not install. Close this window and run RUN_LOCAL.cmd again (a new window sees new programs).' }
}
Note "uv: $Uv"
$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) {
    & $Uv venv --python 3.11.9 .venv
    if ($LASTEXITCODE -ne 0) { Fail 'could not make the Python 3.11.9 environment' }
}
& $Uv pip install --python $Py --compile-bytecode -r requirements.lock
if ($LASTEXITCODE -ne 0) { Fail 'could not install the pinned packages' }
Note (& $Py --version)

# -- 2. Tests --------------------------------------------------------------------------------
if ($SkipTests) { Say '2. Tests skipped (-SkipTests)' }
else {
    Say '2. Offline test suite (about 8 minutes)'
    Invoke-Logged $Py @('-m', 'pytest', '-q', '-p', 'no:cacheprovider')
    if ($LASTEXITCODE -ne 0) { Fail 'the test suite failed on this machine' }
}

# -- 3. Ollama -------------------------------------------------------------------------------
if (-not $SkipOllama) {
    Say '3. Ollama'
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        Note ("GPU: " + (nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader))
    } else { Note 'nvidia-smi not found: is the NVIDIA driver installed? Ollama will be slow on the CPU.' }
    $OllamaPaths = @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", "$env:ProgramFiles\Ollama\ollama.exe")
    $script:Ollama = Find-Exe 'ollama' $OllamaPaths
    if (-not $script:Ollama) {
        Install-WithWinget 'Ollama.Ollama'
        $script:Ollama = Find-Exe 'ollama' $OllamaPaths
        if (-not $script:Ollama) { Fail 'Ollama did not install. Install it from https://ollama.com/download and run this again.' }
    }
    Note "ollama: $script:Ollama"
    # Our own server with fixed settings: the Ollama app's settings (context slider, parallel
    # requests) would otherwise apply.
    Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_NUM_PARALLEL = '1'
    $env:OLLAMA_MAX_LOADED_MODELS = '1'
    $env:OLLAMA_KEEP_ALIVE = '30m'
    $env:OLLAMA_CONTEXT_LENGTH = '16384'
    $script:Server = Start-Process -FilePath $script:Ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Data 'ollama_serve.out.log') -RedirectStandardError (Join-Path $Data 'ollama_serve.log')
    Note 'waiting for the Ollama server (a "timed out" line or two in the log is normal)'
    $up = $false
    foreach ($i in 1..60) { if (Test-OllamaUp) { $up = $true; break }; Start-Sleep -Seconds 1 }
    if (-not $up) { Fail 'the Ollama server did not start (see data\ollama_serve.log)' }
    Note ("Ollama server " + (Invoke-RestMethod "$OllamaUrl/api/version").version + " is up")
}

# -- 4. The two fixes ------------------------------------------------------------------------
$Q4 = 'qwen3:4b-instruct-2507-q4_K_M'      # runs 1 and 2; already downloaded
$Q8 = 'qwen3:4b-instruct-2507-q8_0'        # fix 1: the same model at 8 bits
$Results = @()

function Get-Slug($tag) { return ($tag.ToLower() -replace '[^a-z0-9]+', '-').Trim('-') }

function Initialize-Model($tag, $label) {
    # Download, make the study's copy, check it, point `local` at it. $true if ready.
    Say "4. $label : $tag"
    if ($SkipOllama) {
        # kit test: the runner accepts only the study's model aliases, so `local` goes to the fake model
        Invoke-Logged $Py @('scripts\local_kit.py', 'fake-local')
        if ($LASTEXITCODE -ne 0) { Fail 'could not update models.yaml' }
        return $true
    }
    & $script:Ollama pull $tag | Out-Host     # to the screen, not into the return value
    if ($LASTEXITCODE -ne 0) { Note "could not download $tag"; return $false }
    $slug = Get-Slug $tag
    $derived = "acct-$slug-16k"
    $mfDir = Join-Path $Data 'ollama'
    New-Item -ItemType Directory -Force $mfDir | Out-Null
    $mf = Join-Path $mfDir "$slug.Modelfile"
    Invoke-Logged $Py @('scripts\local_kit.py', 'modelfile', '--base-tag', $tag, '--out', $mf)
    if ($LASTEXITCODE -ne 0) { Fail "could not write the Modelfile for $tag" }
    & $script:Ollama create $derived -f $mf | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail "could not make $derived" }
    $check = Join-Path $Data "local_model_$slug.json"
    Invoke-Logged $Py @('scripts\local_kit.py', 'check', '--model', $derived, '--base-tag', $tag, '--out', $check)
    if ($LASTEXITCODE -ne 0) { Note "$tag failed the pre-run check (see above)"; return $false }
    Invoke-Logged $Py @('scripts\local_kit.py', 'set-model', '--from-check', $check)
    if ($LASTEXITCODE -ne 0) { Fail 'could not update models.yaml' }
    return $true
}

function Invoke-Experiment($exp, $kind, $wording) {
    # One experiment with one CrewAI wording; returns the verdict's exit code
    # (0 qualifies / fixed, 3 not, 4 incomplete).
    if ($Smoke) { $exp += '-smoke' }
    Say "   $exp  ($kind, CrewAI wording $wording)"
    $env:ACCT_CREWAI_WORDING = $wording
    $runArgs = @('-m', 'study.runner', '--experiment', $exp, '--kind', $kind, '--models', 'local', '--grid-seed', '7')
    if ($Smoke) { $runArgs += @('--limit', '3') }
    Invoke-Logged $Py $runArgs
    $ran = $LASTEXITCODE
    $env:ACCT_CREWAI_WORDING = 'default'
    if ($ran -ne 0) { Fail "the runner stopped during $exp" }
    if (-not $Smoke -and $kind -ne 'wording') {
        Invoke-Logged $Py @('-m', 'study.measures', '--experiment', $exp)
        if ($LASTEXITCODE -ne 0) { Note 'measures reported a problem (see above); the verdict below does not depend on them' }
        Invoke-Logged $Py @('-m', 'study.report', '--experiment', $exp)
    }
    $verdictArgs = @('scripts\local_kit.py', 'verdict', '--experiment', $exp)
    if ($Smoke) { $verdictArgs += '--smoke' }
    Invoke-Logged $Py $verdictArgs
    $code = $LASTEXITCODE
    if ($code -eq 4) { Fail "$exp is incomplete; run RUN_LOCAL.cmd again to finish it" }
    return $code
}

$s4 = if ($SkipOllama) { 'fake-kittest' } else { Get-Slug $Q4 }
$s8 = if ($SkipOllama) { 'fake-kittest' } else { Get-Slug $Q8 }
$WordingExps = @("crewai-wording-default-$s4", "crewai-wording-restate-$s4", "crewai-wording-no-frame-$s4")
$RequalifyExp = "requalify-restate-$s4"
$Q8Exp = "qualify2-local-$s8"
$sfx = if ($Smoke) { '-smoke' } else { '' }
$ranRequalify = $false
$ranQ8 = $false

# Fix 2: the CrewAI wording, on the 4-bit model
if (Initialize-Model $Q4 'Fix 2, the CrewAI wording check on the 4-bit model') {
    $codes = @{}
    foreach ($w in @('default', 'restate', 'no-frame')) {
        $codes[$w] = Invoke-Experiment "crewai-wording-$w-$s4" 'wording' $w
        $Results += "CrewAI wording $w : " + $(if ($codes[$w] -eq 0) { 'fixed' } else { 'not fixed' })
    }
    if ($codes['restate'] -eq 0 -and -not $Smoke) {
        Note 'the restated wording fixed the three tasks: the full qualification with it, on fresh seeds'
        $c = Invoke-Experiment $RequalifyExp 'requalify' 'restate'
        $ranRequalify = $true
        $Results += "4-bit model, restated wording, fresh seeds : " + $(if ($c -eq 0) { 'QUALIFIES' } else { 'does not qualify' })
    }
} else { $Results += "$Q4 : not ready (see the log)" }

# Fix 1: the same model at 8 bits, CrewAI as it is
if (Initialize-Model $Q8 'Fix 1, the sharper copy of the model (8 bits)') {
    $c = Invoke-Experiment $Q8Exp 'qualify' 'default'
    $ranQ8 = $true
    $Results += "$Q8 : " + $(if ($c -eq 0) { 'QUALIFIES' } else { 'does not qualify' })
} else { $Results += "$Q8 : not ready (see the log)" }

# -- 5. Results ------------------------------------------------------------------------------
Stop-OwnOllama
$mins = [math]::Round(((Get-Date) - $Started).TotalMinutes)
Say "Finished in $mins minutes"
$Results | ForEach-Object { Note $_ }
if (-not $Smoke) {
    $sumArgs = @('scripts\local_kit.py', 'summary', '--wording', (($WordingExps | ForEach-Object { $_ + $sfx }) -join ','))
    if ($ranRequalify) { $sumArgs += @('--requalify', $RequalifyExp) }
    if ($ranQ8) { $sumArgs += @('--q8', $Q8Exp) }
    Say 'Which fix worked'
    Invoke-Logged $Py $sumArgs
}
Stop-Transcript | Out-Null
if (-not $NoZip) {
    $desk = [Environment]::GetFolderPath('Desktop')
    $zip = Join-Path $desk "ACCT-local-results-$Stamp.zip"
    Copy-Item (Join-Path $Root 'models.yaml') (Join-Path $Data 'models.yaml.used') -Force
    Compress-Archive -Path (Join-Path $Data '*') -DestinationPath $zip -Force
    Write-Host ''
    Write-Host "Results: $zip" -ForegroundColor Green
    Write-Host 'Bring this zip back to the project laptop.' -ForegroundColor Green
}
exit 0
