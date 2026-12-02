# v2 analysis: what worked, where, and why (one year of Pilot Rush UA).
# Usage (from the project root):  .\run_v2.ps1          (about 4 minutes)
$ErrorActionPreference = "Stop"
$steps = @(
    "-m src_v2.creative_model",
    "-m src_v2.source_apps",
    "-m src_v2.tests_vs_reality",
    "-m src_v2.report",
    "-m evaluation_v2.eval_creative_model",
    "-m evaluation_v2.eval_elements"
)
foreach ($s in $steps) {
    Write-Host "`n=== python $s ===" -ForegroundColor Cyan
    Invoke-Expression "python -W ignore $s"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s" -ForegroundColor Red; exit 1 }
}
Write-Host "`nReport: outputs_v2\insights_report.md" -ForegroundColor Green
