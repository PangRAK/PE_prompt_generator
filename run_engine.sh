
# CUDA_VISIBLE_DEVICES=1 python coupang_inference_with_engine.py \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown" \
# --text_json_path "/workspace/sangrak/perception_models/data/text_features_SoilAPO.json" \
# --output_path /workspace/sangrak/perception_models/results \
# --topk 13 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 2 \
# --split_size 4 \
# --split_k 1 \
# --category Soil \
# --detail APO \
# --save_video \
# --prompt \

CUDA_VISIBLE_DEVICES=1 python coupang_inference_with_engine.py \
--video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown" \
--text_json_path "/workspace/sangrak/perception_models/data/text_features_Soil1st.json" \
--output_path /workspace/sangrak/perception_models/results \
--topk 13 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--save_speed 2 \
--split_size 4 \
--split_k 4 \
--category Soil \
--detail 1st \
--save_video \
--prompt \