# python coupang_inference.py \
# --video_path "/workspace/nas_192/Coupang/data/쿠팡 현장/0807/outside/event" \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --split_size 1 \
# --split_k 1 \
# --category "쿠팡현장" \
# --detail Augmentation_v0_5 \
# --prompt \
# --save_video


python coupang_inference.py \
--video_path "/workspace/nas_192/Coupang/data/쿠팡 현장/0807/inside/event" \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--split_size 1 \
--split_k 1 \
--category "쿠팡현장" \
--detail Augmentation_v0_5 \
--prompt \
--save_video


# python coupang_inference.py \
# --video_path "/workspace/nas_192/Coupang/data/이벤트 긴 비디오 모음/all_rename" \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --split_size 1 \
# --split_k 2 \
# --category "All" \
# --detail Augmentation_v0_5 \
# --prompt \
# --save_video