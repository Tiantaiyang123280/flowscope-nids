param([int]$Port = 8000, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    python -m venv .venv
    & $pythonPath -m pip install -r requirements.lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Python dependencies could not be installed.' }
}
if (-not (Test-Path -LiteralPath 'data\processed\unsw-nb15\manifest.json')) {
    & $pythonPath -m flowscope.data download
    & $pythonPath -m flowscope.data prepare
    if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
}
if (-not (Test-Path -LiteralPath 'frontend\dist\index.html')) {
    Push-Location -LiteralPath 'frontend'
    try {
        npm.cmd ci --no-audit --no-fund
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}
Write-Host "FlowScope: http://127.0.0.1:$Port"
if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port" }
& $pythonPath -m uvicorn flowscope.api:app --host 127.0.0.1 --port $Port --no-access-log
