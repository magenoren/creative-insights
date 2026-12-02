# Analysis of data v3 (rational playbook): same pipeline as v2, outputs in outputs_v3/
# Usage (from the project root):  .\run_v3.ps1          (about 7 minutes)
$ErrorActionPreference = "Stop"
$env:UA_VERSION = "v3"
$steps = @(
    "-m src_v2.creative_model",
    "-m src_v2.test_vs_roas",
    "-m src_v2.source_apps",
    "-m src_v2.tests_vs_reality",
    "-m evaluation_v2.eval_creative_model",
    "-m evaluation_v2.eval_elements",
    "-m src_v2.report",
    "-m src_v2.plan",
    "generator_v3/follow_plan.py",
    "-m src_v2.close_the_loop",
    "-m evaluation_v2.eval_close_the_loop"
)
foreach ($s in $steps) {
    Write-Host "`n=== python $s ===" -ForegroundColor Cyan
    Invoke-Expression "python -W ignore $s"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s" -ForegroundColor Red; exit 1 }
}
Write-Host "`nReport: outputs_v3\insights_report.md   Plan: outputs_v3\plan\creative_plan.xlsx   Loop: outputs_v3\close_the_loop.md" -ForegroundColor Green
