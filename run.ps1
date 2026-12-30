param(
    [Parameter(Mandatory=$true, Position=0)][string]$InputFile,
    [ValidateSet('whisper','gigaam')][string]$Backend = 'whisper',
    [double]$LimitSeconds = 0
)
$ErrorActionPreference = 'Stop'
$configName = 'config.json'
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'config.local.json')) { $configName = 'config.local.json' }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$taskConfig = Get-Content -LiteralPath (Join-Path $PSScriptRoot $configName) -Raw -Encoding UTF8 | ConvertFrom-Json
$taskPython = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $taskConfig.python))
& $taskPython -B (Join-Path $PSScriptRoot 'transcribe.py') $InputFile --backend $Backend --limit-seconds $LimitSeconds
exit $LASTEXITCODE
