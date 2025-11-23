#!/usr/bin/env bash
# Minimal smoke test for HierFL with atlas enabled.
set -euo pipefail

# Usage: bash scripts/run_smoke_example.sh [DATASET_ROOT]
ROOT=${1:-data}

python hierfavg.py \
  --dataset cifar10 \
  --dataset_root "$ROOT" \
  --num_clients 2 \
  --num_edges 1 \
  --num_communication 1 \
  --num_edge_aggregation 1 \
  --num_local_update 1 \
  --batch_size 8 \
  --model cnn_tutorial \
  --dirichlet_alpha 0.1 \
  --enable_atlas 1 \
  --gmm_components 3 \
  --gmm_max_batches 2 \
  --atlas_output_dir artifacts/atlases/smoke
