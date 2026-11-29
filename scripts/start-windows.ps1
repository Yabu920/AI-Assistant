<#
.SYNOPSIS
Starts the local Windows demo without requiring Docker or WSL.
Run Backend and Frontend in separate PowerShell terminals.
This is a mock-only, loopback demo. Offline comparisons are simulated.
#>
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Backend','Frontend')]
    [string]$Service,
    [switch]$Install
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Assert-NativeSuccess([string]$Operation) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Operation failed (exit code $LASTEXITCODE). See the output above."
    }
}

if ($Service -eq 'Backend') {
    $python = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
    if (-not (Test-Path $python)) {
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            & py.exe -3.11 -m venv .venv
        } else {
            & python.exe -m venv .venv
        }
        Assert-NativeSuccess 'Create Python virtual environment'
        $Install = $true
    }

    & $python -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ required'"
    Assert-NativeSuccess 'Python version check'
    if (-not $Install) {
        & $python -c "import fastapi, uvicorn, numpy, matplotlib, httpx, pydantic" 2>$null
        if ($LASTEXITCODE -ne 0) { $Install = $true }
    }
    if ($Install) {
        & $python -m pip install -r requirements.lock.txt
        Assert-NativeSuccess 'Install locked Python dependencies'
    }

    # Do not load .env or change an existing experiment database.
    $env:PYTHONPATH = Join-Path (Get-Location).Path 'backend\src'
    $env:LLM_PROVIDER = 'mock'
    $env:API_ALLOW_HTTP = 'false'
    $env:API_STATE_DB = 'artifacts/api/windows-demo.sqlite3'
    $env:FRONTEND_ORIGIN = 'http://127.0.0.1:5173'
    Write-Host 'Mock-only API: http://127.0.0.1:8000/docs'
    Write-Host 'Without Docker, live generation remains disabled. Simulated comparison is available.'
    & $python -m uvicorn assistant.api.main:app --host 127.0.0.1 --port 8000 --workers 1
    Assert-NativeSuccess 'Backend server'
} else {
    Set-Location frontend
    $npm = (Get-Command npm.cmd -ErrorAction Stop).Source
    & node.exe -e "const [a,b]=process.versions.node.split('.').map(Number); if(a<20 || (a===20 && b<19)) process.exit(1)"
    Assert-NativeSuccess 'Node version check (requires 20.19+)'
    if ($Install -or -not (Test-Path 'node_modules\.bin\vite.cmd')) {
        & $npm ci
        Assert-NativeSuccess 'Install locked frontend dependencies'
    }
    $env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'
    Write-Host 'Dashboard: http://127.0.0.1:5173'
    & $npm run dev -- --port 5173 --strictPort
    Assert-NativeSuccess 'Frontend server'
}
