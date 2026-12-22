# Run the pinned benchmark without importing the site-packages of a different environment.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$previousRevision = $env:TABPFN_REVISION
Push-Location -LiteralPath $root
try {
    $env:TABPFN_REVISION = '1'
    # The dev launcher owns cache routing under PROJECT_WORK_DIR.
    & python -B -m src.utils.dev run --extra dev -- python -B @args
    $code = $LASTEXITCODE
} finally {
    $env:TABPFN_REVISION = $previousRevision
    Pop-Location
}
exit $code
