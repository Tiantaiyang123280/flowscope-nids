param([int]$Port = 8000, [switch]$NoBrowser, [switch]$CourseDemo, [switch]$Lecture)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Lecture) {
    if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
        $api=Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ($api.version -ne '3.0.0') { throw "Choose a free port." }
        if (!$NoBrowser) { Start-Process "http://127.0.0.1:$Port/#lecture" }
        return
    }
    $shared=Join-Path $PSScriptRoot '..\..\..\.venv\Scripts\python.exe'
    if (!(Test-Path $pythonPath) -and (Test-Path $shared) -and (Test-Path '..\..\..\flowscope\api.py')) {
        $pythonPath=$shared
    }
}
if (-not (Test-Path -LiteralPath $pythonPath)) {
    python -m venv .venv
    & $pythonPath -m pip install -r requirements.lock.txt
    if ($LASTEXITCODE -ne 0) { throw 'Python dependencies could not be installed.' }
}
if ($Lecture) {
    Write-Host "Opening TCP lecture mode"
} elseif ($CourseDemo) {
    & $pythonPath -m flowscope.course_demo
    if ($LASTEXITCODE -ne 0) { throw 'Course demo preparation failed.' }
} elseif (-not (Test-Path -LiteralPath 'data\processed\unsw-nb15\manifest.json')) {
    & $pythonPath -m flowscope.data download
    if ($LASTEXITCODE -ne 0) { throw 'Data download failed.' }
    & $pythonPath -m flowscope.data prepare
    if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
}
if (-not (Test-Path -LiteralPath 'frontend\dist\index.html')) {
    Push-Location -LiteralPath 'frontend'
    try {
        npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependencies could not be installed.' }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}
$url="http://127.0.0.1:$Port/"
if ($Lecture) { $url += '#lecture' }
Write-Host "FlowScope: $url"
if (!$NoBrowser) {
    $open = {param($url,$port)
        for ($i=0;$i -lt 90;$i++){
            try {
                if ((Invoke-RestMethod "http://127.0.0.1:$port/api/health" -TimeoutSec 1).version -eq '3.0.0'){
                    Start-Process $url
                    break
                }
            } catch {}
            Start-Sleep -Milliseconds 500
        }
    }
    Start-Job -ScriptBlock $open -ArgumentList $url,$Port | Out-Null
}
& $pythonPath -m uvicorn flowscope.api:app --host 127.0.0.1 --port $Port --no-access-log
