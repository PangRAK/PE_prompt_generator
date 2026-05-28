

# # IMAGE ===================================================
python coupang_inference.py \
--video_path "/workspace/nas_192/Project/F1_Lab/01_Dataset/01_뱅가드헬스케어/제공데이터/falldown" \
--output_path /workspace/sangrak/perception_models/results \
--topk 13 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--category 뱅가드헬스케어 \
--detail Final \
--save_video
# --prompt \


# # VIDEO ===================================================
# python video_inference.py \
# --video_path /workspace/cheeun/AI_data/Project/SOOP/02_ActionData/normal \
# --output_path /workspace/sangrak/perception_models/results \
# --topk 13 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --classes 0,1,2,3,4 \
# --prompt \
# --window_size 5 \
# --w_interval 2 \
# --category soop_video \
# --detail normal \
# --save_video