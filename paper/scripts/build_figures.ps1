param(
    [string[]]$Sources
)

$ErrorActionPreference = 'Stop'
$paperRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceRoot = (Resolve-Path (Join-Path $paperRoot '..')).Path
$tectonic = Join-Path $paperRoot 'tools\tectonic\tectonic.exe'
$python = Join-Path $paperRoot '.venv\Scripts\python.exe'
$buildDir = Join-Path $paperRoot 'build\figures'
$renderRoot = Join-Path $workspaceRoot 'tmp\figures'
$tectonicCache = Join-Path $paperRoot '.tectonic-cache'
$callerRoot = (Get-Location).Path

$manifest = @(
    'figures\jocs_01_surface_arbitrage.tex',
    'figures\jocs_02_method_evolution.tex',
    'figures\jocs_04_arbfree_vae_pipeline.tex',
    'figures\jocs_05_constraint_taxonomy.tex',
    'figures\jocs_06_evaluation_pipeline.tex',
    'figures\jocs_08_smile_deformations.tex'
)

if (-not $Sources -or $Sources.Count -eq 0) {
    $Sources = $manifest
}

New-Item -ItemType Directory -Force -Path $buildDir,$renderRoot,$tectonicCache | Out-Null
$env:TECTONIC_CACHE_DIR = $tectonicCache

Push-Location $paperRoot
try {
    foreach ($sourceName in $Sources) {
        $candidate = if ([System.IO.Path]::IsPathRooted($sourceName)) {
            $sourceName
        } else {
            $callerCandidate = Join-Path $callerRoot $sourceName
            if (Test-Path -LiteralPath $callerCandidate) {
                $callerCandidate
            } else {
                Join-Path $paperRoot $sourceName
            }
        }
        if (-not (Test-Path -LiteralPath $candidate)) {
            throw "Figure source is missing: $candidate"
        }
        $source = (Resolve-Path -LiteralPath $candidate).Path
        & $tectonic -X compile $source --outdir $buildDir --keep-logs
        if ($LASTEXITCODE -ne 0) { throw "Figure compilation failed: $source" }

        $figureId = [System.IO.Path]::GetFileNameWithoutExtension($source)
        $pdf = Join-Path $buildDir ($figureId + '.pdf')
        if (-not (Test-Path -LiteralPath $pdf) -or (Get-Item -LiteralPath $pdf).Length -eq 0) {
            throw "Figure PDF is missing or empty: $pdf"
        }
        $renderDir = Join-Path $renderRoot $figureId
        & $python (Join-Path $paperRoot 'scripts\render_pdf.py') $pdf $renderDir 240 --figure
        if ($LASTEXITCODE -ne 0) { throw "Figure rendering failed: $pdf" }
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $pdf).Hash
        Write-Output "$figureId`t$pdf`t$hash"
    }
} finally {
    Pop-Location
}
