python coupang_inference.py \
--video_path "/workspace/nas_192/Coupang/data/이벤트 긴 비디오 모음/all" \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 7 \
--queue_size 4 \
--alarm_duration_threshold 2 \
--input_fps 2 \
--category "이벤트 긴 비디오 모음_all_SmokeImprove" \
--detail 16100 \
--save_video
# --video_path /workspace/nas_192/Coupang/demo_ktt/smoking \
# --video_path /workspace/nas_192/Coupang/test_videos_0721/all \



# python coupang_inference.py \
# --video_path /workspace/nas_192/Coupang/generation_videos/실외1 \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 35 \
# --queue_size 4 \
# --alarm_duration_threshold 2 \
# --input_fps 2 \
# --category [rak]generation \
# --detail coupang_fire_change \
# --save_video