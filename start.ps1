$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$Python = if (Test-Path -LiteralPath ".venv\Scripts\python.exe") {
    ".venv\Scripts\python.exe"
} else {
    "python"
}

& $Python -m app.cli ensure-password
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python -m app.cli check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$LanAddress = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.PrefixOrigin -ne "WellKnown" } |
    Select-Object -First 1 -ExpandProperty IPAddress

Write-Host "Local: http://127.0.0.1:7860"
if ($LanAddress) { Write-Host "LAN:   http://${LanAddress}:7860" }
Write-Host "Press Ctrl+C to stop the service."

& $Python -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port 7860
