#!/usr/bin/env bash
# analysis CSV (프레임별 이벤트 IoU) vs 이벤트별 GT CSV (프레임별 0/1 라벨)
# → 이벤트별 최적 IoU 임계값 탐색
#
# 규칙:
#   IoU <  threshold  → 알림 (positive)
#   IoU >= threshold  → 이벤트 아님 (negative)
#
# analysis CSV에 비어있는 프레임 구간은 채우지 않고, 있는 프레임만으로 평가.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BENCH_ROOT="/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench"

python "${SCRIPT_DIR}/04_FindOptimalThreshold.py" \
    --analysis_path "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/analysis" \
    --gt_paths "falldown=${BENCH_ROOT}/GangNam_Falldown/dataset/falldown" \
    --output_path "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/threshold_search" \
    --thr_min 0.0 \
    --thr_max 1.0 \
    --thr_step 0.01 \
    --metric f1

    # --gt_paths "falldown=${BENCH_ROOT}/Soil_v2_Falldown/dataset/falldown,fire=${BENCH_ROOT}/Soil_v2_Fire/dataset/fire,smoke=${BENCH_ROOT}/Soil_v2_Smoke/dataset/smoke" \