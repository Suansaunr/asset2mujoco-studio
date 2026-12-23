$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  Write-Error "Missing project venv at $Py"
}
Set-Location $Root
Write-Host "Starting Asset2MuJoCo Studio at http://127.0.0.1:8765 ..." -ForegroundColor Cyan
& $Py -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
