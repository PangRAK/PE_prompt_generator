#!/usr/bin/env bash

set -euo pipefail

# python /workspace/sangrak/perception_models/96_evaluation.py \
#   --pred-dir "/workspace/sangrak/perception_models/results/Bench_Soil_v2_분포분석_0.2hist_APO/pred_falldown" \
#   --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown"

# python /workspace/sangrak/perception_models/96_evaluation.py \
#   --pred-dir "/workspace/sangrak/perception_models/results/Bench_Soil_v2_분포분석_0.2hist_APO/pred_fire" \
#   --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Fire/dataset/fire"

# python /workspace/sangrak/perception_models/96_evaluation.py \
#   --pred-dir "/workspace/sangrak/perception_models/results/Bench_Soil_v2_분포분석_0.2hist_APO/pred_smoke" \
#   --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Smoke/dataset/smoke"

python /workspace/sangrak/perception_models/96_evaluation.py \
  --pred-dir "/workspace/sangrak/perception_models/results/Soil_1st/pred_falldown" \
  --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown"

python /workspace/sangrak/perception_models/96_evaluation.py \
  --pred-dir "/workspace/sangrak/perception_models/results/Soil_1st/pred_fire" \
  --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Fire/dataset/fire"

python /workspace/sangrak/perception_models/96_evaluation.py \
  --pred-dir "/workspace/sangrak/perception_models/results/Soil_1st/pred_smoke" \
  --gt-dir "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Smoke/dataset/smoke"
