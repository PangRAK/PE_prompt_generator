

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


# Soil_v2
CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/01_TuningFree_v3.py" \
--video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown" \
--output_path /workspace/sangrak/perception_models/results \
--text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v3.json \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--save_speed 8 \
--split_size 3 \
--split_k 3 \
--category Bench_Soil_v3 \
--detail 분포분석_0.4hist_suffix \
--iou_threshold 0.4 \
--iou_mode hist \
--iou_hist_bins 80 \
--save_video \
--display

 