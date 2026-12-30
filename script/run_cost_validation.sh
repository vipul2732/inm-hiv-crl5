#!/usr/bin/env bash
# Cost-versus-accuracy perturbations for the three base models.
# Uses the corrected variance terms and the sigmoid true-model reference.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$ROOT/results}"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-$ROOT/cost_validation}"
mkdir -p "$OUTPUT_BASE_DIR"
for dataset in cullin_wt_config_multi_seeds cullin_vif_config_multi_seeds cullin_mock_config_multi_seeds; do
  out="${OUTPUT_BASE_DIR}/${dataset}"
  mkdir -p "$out"
  python "$ROOT/script/validate_model_cost_perturbations.py" \
    --results-dir "$RESULTS_DIR" \
    --dataset "$dataset" \
    --output "$out"
done
