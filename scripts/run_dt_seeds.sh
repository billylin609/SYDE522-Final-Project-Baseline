#!/usr/bin/env bash
# Train + evaluate the decision tree on MATR-1, MATR-2 and CLO for seeds 0-9.
# Run from the repo root (same layout as run_all_rul_baseline.sh).
WORKSPACE_ROOT=./workspaces_new
for ds in matr_1 matr_2 clo; do
  CONFIG=configs/baselines/sklearn/dt/$ds.yaml
  WORKSPACE=$WORKSPACE_ROOT/baselines/sklearn/dt/$ds
  mkdir -p "$WORKSPACE"
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    batteryml run "$CONFIG" --workspace "$WORKSPACE" --train --eval \
      --seed $seed --skip_if_executed false | tee "$WORKSPACE/log.$seed"
  done
done
