param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8501,
    [string]$DataDirectory,
    [switch]$Install,
    [switch]$Headless,
    [switch]$Legacy
)

$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = "$PSScriptRoot;$PSScriptRoot/src"
if ($DataDirectory) {
    $env:HYPNOTRUST_STUDIO_DATA = [IO.Path]::GetFullPath($DataDirectory)
}
$studioEnvironment = Join-Path $PSScriptRoot '.venv-studio'
$localPython = Join-Path $studioEnvironment 'Scripts/python.exe'
Push-Location (Join-Path $PSScriptRoot 'app')
try {
    if ($Install -and -not (Test-Path -LiteralPath $localPython)) {
        python -m venv $studioEnvironment
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $python = if (Test-Path -LiteralPath $localPython) { $localPython } else { 'python' }
    if ($Install) {
        & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements-studio.txt')
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $python -m pip check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    $entrypoint = if ($Legacy) { 'studio.py' } else { 'studio_ux.py' }
    $argsStudio = @(
        '-B', '-m', 'streamlit', 'run', $entrypoint,
        '--server.address=127.0.0.1', "--server.port=$Port",
        '--server.maxUploadSize=512', '--browser.gatherUsageStats=false'
    )
    if ($Headless) { $argsStudio += '--server.headless=true' }
    & $python @argsStudio
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
