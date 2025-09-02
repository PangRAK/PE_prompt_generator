
python coupang_inference.py \
--video_path "/workspace/nas_192/sangrak/datasets/smoke" \
--output_path /workspace/nas_192/KTR/results/ \
--topk 13 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--split_size 1 \
--split_k 1 \
--category "smoke" \
--detail aug_v_6 \
--classes 0,3 \
--prompt \
--save_video
# --classes 0,3 \
# --classes 0,2 \
# --classes 0,2,3 \