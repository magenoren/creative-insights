# Runs the whole pipeline and all evaluations, stopping at the first failure.
# Usage (from the project root):  .\run_all.ps1
$ErrorActionPreference = "Stop"
$steps = @(
    "generator/generate_data.py",
    "-m src.build_dataset",
    "-m src.creative_ranking",
    "-m src.attribute_model",
    "-m src.validate_out_of_time",
    "-m src.campaign_plan",
    "-m src.campaign_workbooks",
    "-m evaluation.eval_matching",
    "-m evaluation.eval_ranking",
    "-m evaluation.eval_attribute_model",
    "-m evaluation.eval_campaign_plan"
)
foreach ($s in $steps) {
    Write-Host "`n=== python $s ===" -ForegroundColor Cyan
    Invoke-Expression "python $s"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s" -ForegroundColor Red; exit 1 }
}
