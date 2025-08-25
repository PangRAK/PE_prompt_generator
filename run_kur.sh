python krunianto_inference.py \
--video_path "/workspace/nas_192/Coupang/data/쿠팡 현장/0807_event_crop" \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 1 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--category "쿠팡현장" \
--detail kur_optimization \
--prompt \
--save_video


# python coupang_inference.py \
# --video_path "/workspace/nas_192/Coupang/data/쿠팡 현장/0807_event_crop" \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --category "쿠팡현장" \
# --detail cut \
# --prompt \
# --save_video