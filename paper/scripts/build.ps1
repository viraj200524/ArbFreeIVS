$ErrorActionPreference = 'Stop'
$paperRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceRoot = (Resolve-Path (Join-Path $paperRoot '..')).Path
$tectonic = Join-Path $paperRoot 'tools\tectonic\tectonic.exe'
$python = Join-Path $paperRoot '.venv\Scripts\python.exe'
$buildDir = Join-Path $paperRoot 'build'
$tectonicCache = Join-Path $paperRoot '.tectonic-cache'
$finalDir = Join-Path $workspaceRoot 'output\pdf'
$finalPdf = Join-Path $finalDir 'ArbFreeIVS_Survey.pdf'
$renderDir = Join-Path $workspaceRoot 'tmp\pdfs\arbfreeivs'

if (-not (Test-Path -LiteralPath $tectonic)) {
    throw "Tectonic is missing at $tectonic"
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment is missing at $python"
}

New-Item -ItemType Directory -Force -Path $buildDir,$finalDir,$renderDir,$tectonicCache | Out-Null
$env:TECTONIC_CACHE_DIR = $tectonicCache
& $python (Join-Path $paperRoot 'scripts\validate_manuscript.py') $paperRoot
if ($LASTEXITCODE -ne 0) { throw "Manuscript validation failed" }

& (Join-Path $paperRoot 'scripts\build_figures.ps1')
if ($LASTEXITCODE -ne 0) { throw "Standalone figure build failed" }

Push-Location $paperRoot
try {
    & $tectonic -X compile survey.tex --outdir $buildDir --keep-logs --keep-intermediates
    if ($LASTEXITCODE -ne 0) { throw "Tectonic compilation failed" }
} finally {
    Pop-Location
}

Copy-Item -Force (Join-Path $buildDir 'survey.pdf') $finalPdf
& $python (Join-Path $paperRoot 'scripts\inspect_build.py') (Join-Path $buildDir 'survey.log') $finalPdf
if ($LASTEXITCODE -ne 0) { throw "Build inspection failed" }
& $python (Join-Path $paperRoot 'scripts\render_pdf.py') $finalPdf $renderDir
if ($LASTEXITCODE -ne 0) { throw "PDF rendering failed" }
Get-FileHash -Algorithm SHA256 $finalPdf
