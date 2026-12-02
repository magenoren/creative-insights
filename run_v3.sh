#!/usr/bin/env bash
# Mac / Linux equivalent of run_v3.ps1:  bash run_v3.sh   (about 7 minutes)
set -e
export UA_VERSION=v3
for s in "-m src_v2.creative_model" "-m src_v2.test_vs_roas" "-m src_v2.source_apps" "-m src_v2.tests_vs_reality" \
         "-m evaluation_v2.eval_creative_model" "-m evaluation_v2.eval_elements" "-m src_v2.report" "-m src_v2.plan" \
         "generator_v3/follow_plan.py" "-m src_v2.close_the_loop" "-m evaluation_v2.eval_close_the_loop"; do
  echo "=== python $s"; python -W ignore $s
done
echo "Report: outputs_v3/insights_report.md  Plan: outputs_v3/plan/creative_plan.xlsx  Loop: outputs_v3/close_the_loop.md"
