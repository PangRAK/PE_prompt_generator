
CUDA_VISIBLE_DEVICES=1 python 00_Similarity_Mean_Category_based_Scaling.py \
--video_path "/workspace/nas_192/Project/F1_Lab/01_Dataset/01_뱅가드헬스케어/제공데이터/falldown" \
--output_path /workspace/sangrak/perception_models/results \
--text_json_path /workspace/sangrak/perception_models/data/text_features_default.json \
--id_folder_matching /workspace/sangrak/perception_models/data/tuning_free/id_folder_matching.json \
--event_threshold 0.5 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--save_speed 1 \
--split_size 1 \
--split_k 1 \
--category 뱅가드 \
--detail tuning_free_4 \
--save_video \
--prompt
