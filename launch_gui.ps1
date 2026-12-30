$ErrorActionPreference = 'Stop'
$configName = 'config.json'
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'config.local.json')) { $configName = 'config.local.json' }
try {
    $config = Get-Content -LiteralPath (Join-Path $PSScriptRoot $configName) -Raw -Encoding UTF8 | ConvertFrom-Json
    $python = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $config.python))
    $pythonw = Join-Path (Split-Path $python -Parent) 'pythonw.exe'
    if (-not (Test-Path -LiteralPath $pythonw)) { $pythonw = $python }
    if (-not (Test-Path -LiteralPath $pythonw)) { throw "Python executable not found: $pythonw" }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    Start-Process -FilePath $pythonw -ArgumentList @('-B', ('"{0}"' -f (Join-Path $PSScriptRoot 'gui.py'))) -WorkingDirectory $PSScriptRoot
} catch {
    Write-Error $_ -ErrorAction Continue
    Read-Host 'Press Enter to close'
    exit 1
}
