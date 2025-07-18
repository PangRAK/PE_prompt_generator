# python coupang_inference_before.py \
# --video_path /workspace/nas_192/Coupang/generation_videos/실내1 \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 7 \
# --category [rak]visualization \
# --detail 12100 \
# --save_video True


# python coupang_inference_before.py \
# --video_path /workspace/nas_192/Coupang/generation_videos/실내2 \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 7 \
# --category [rak]visualization \
# --detail 12100 \
# --save_video True


# python coupang_inference_before.py \
# --video_path /workspace/nas_192/Coupang/generation_videos/실외1 \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 7 \
# --category [rak]visualization \
# --detail 12100 \
# --save_video True


# python coupang_inference_before.py \
# --video_path /workspace/nas_192/Coupang/total \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 7 \
# --category [rak]visualization \
# --detail 12100 \
# --save_video True


python visualization.py \
--video_path /workspace/nas_192/Coupang/fire/fixed_videos \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 1 \
--category [rak]visualization_gradcam \
--detail 12100 \
--save_video True