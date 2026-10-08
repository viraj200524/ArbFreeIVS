$ErrorActionPreference = 'Stop'
$paperRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workspaceRoot = (Resolve-Path (Join-Path $paperRoot '..')).Path
$submissionDir = Join-Path $workspaceRoot 'output\submission'
$sourceDir = Join-Path $submissionDir 'ArbFreeIVS_JOCS'
$previewSource = Join-Path $paperRoot 'build\preview-src'
$previewBuild = Join-Path $paperRoot 'build\preview'
$previewPdf = Join-Path $workspaceRoot 'output\pdf\ArbFreeIVS_Survey_5p_preview.pdf'
$renderDir = Join-Path $workspaceRoot 'tmp\pdfs\arbfreeivs-5p'
$tectonic = Join-Path $paperRoot 'tools\tectonic\tectonic.exe'
$python = Join-Path $paperRoot '.venv\Scripts\python.exe'
$tectonicCache = Join-Path $paperRoot '.tectonic-cache'

& $python (Join-Path $paperRoot 'scripts\package_submission.py') $paperRoot $submissionDir
if ($LASTEXITCODE -ne 0) { throw 'Refreshing the flat submission source failed.' }

if (-not (Test-Path -LiteralPath (Join-Path $sourceDir 'survey.tex'))) {
    throw 'The refreshed flat submission source is missing survey.tex.'
}

New-Item -ItemType Directory -Force -Path $previewSource,$previewBuild,(Split-Path $previewPdf),$renderDir,$tectonicCache | Out-Null
Get-ChildItem -LiteralPath $previewSource -File | Remove-Item -Force
Get-ChildItem -LiteralPath $sourceDir -File | Copy-Item -Destination $previewSource -Force

Get-ChildItem -LiteralPath $previewSource -Filter '*.tex' | ForEach-Object {
    $text = Get-Content -LiteralPath $_.FullName -Raw
    $text = $text.Replace('\begin{table}[tbp]', '\begin{table*}[tbp]')
    $text = $text.Replace('\end{table}', '\end{table*}')
    $text = $text.Replace(
        '\renewcommand{\arraystretch}{1.13}',
        '\renewcommand{\arraystretch}{1.04}'
    )
    if ($_.Name -eq '04_taxonomy.tex') {
        $text = $text.Replace(
            '\begin{tabular}{@{}c L{2.00cm}c L{1.35cm}L{2.20cm}L{2.50cm}L{2.80cm}@{}}',
            '\begin{tabular}{@{}c L{2.25cm}c L{1.55cm}L{2.55cm}L{3.05cm}L{3.55cm}@{}}'
        )
        # Keep Figure 3 and Table 1 on separate top-float pages so body text
        # flows between them instead of leaving a float-only page.
        $text = $text.Replace('\begin{table*}[tbp]', '\begin{table*}[t]')
    }
    if ($_.Name -eq '06_computational_comparison.tex') {
        $text = $text.Replace(
            '\begin{tabular}{@{}c L{1.90cm}L{2.20cm}L{2.20cm}L{3.40cm}L{2.40cm}@{}}',
            '\begin{tabular}{@{}c L{2.05cm}L{2.45cm}L{2.45cm}L{3.90cm}L{2.75cm}@{}}'
        )
        $text = $text.Replace(
            '\begin{tabular}{@{}c L{1.85cm}L{1.80cm}L{1.60cm}L{1.50cm}L{1.80cm}L{3.20cm}@{}}',
            '\begin{tabular}{@{}c L{2.05cm}L{2.00cm}L{1.80cm}L{1.70cm}L{2.05cm}L{3.90cm}@{}}'
        )
        # Keep the two comparison tables as top floats, one per text page.
        # Allowing both into the float-page queue leaves page 9 half empty.
        $text = $text.Replace('\begin{table*}[tbp]', '\begin{table*}[t]')
        $text = "\setcounter{dbltopnumber}{1}`r`n" + $text
    }
    $text = $text.Replace(
        '\begin{table*}[tbp]',
        "\begin{table*}[tbp]`r`n\setlength{\abovecaptionskip}{3pt}"
    )
    $text = $text.Replace(
        '\begin{table*}[t]',
        "\begin{table*}[t]`r`n\setlength{\abovecaptionskip}{3pt}"
    )
    if ($_.Name -eq 'survey.tex') {
        $text = $text.Replace(
            '\documentclass[preprint,12pt]{elsarticle}',
            "\documentclass[final,5p,times,twocolumn]{elsarticle}`r`n" +
            "\raggedbottom`r`n" +
            "\setcounter{dbltopnumber}{1}`r`n" +
            "\setlength{\dbltextfloatsep}{12pt plus 1pt minus 1pt}`r`n" +
            '\setlength{\textfloatsep}{12pt plus 1pt minus 1pt}'
        )
    }
    Set-Content -LiteralPath $_.FullName -Value $text -Encoding utf8 -NoNewline
}

$env:TECTONIC_CACHE_DIR = $tectonicCache
Push-Location $previewSource
try {
    & $tectonic -X compile survey.tex --outdir $previewBuild --keep-logs --keep-intermediates
    if ($LASTEXITCODE -ne 0) { throw '5p preview compilation failed' }
} finally {
    Pop-Location
}

Copy-Item -Force (Join-Path $previewBuild 'survey.pdf') $previewPdf
& $python (Join-Path $paperRoot 'scripts\inspect_build.py') (Join-Path $previewBuild 'survey.log') $previewPdf
if ($LASTEXITCODE -ne 0) { throw '5p preview inspection failed' }
& $python (Join-Path $paperRoot 'scripts\render_pdf.py') $previewPdf $renderDir
if ($LASTEXITCODE -ne 0) { throw '5p preview rendering failed' }
Get-FileHash -Algorithm SHA256 $previewPdf

& $python (Join-Path $paperRoot 'scripts\inspect_pagination.py') $previewPdf 13
if ($LASTEXITCODE -ne 0) { throw '5p pagination inspection failed' }
