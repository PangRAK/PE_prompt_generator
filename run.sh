python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/normal/fixed_videos \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category normal \
--detail 11400 \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/falldown/fixed_videos \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category falldown \
--detail 11400 \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/fire/fixed_videos \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category fire \
--detail 11400 \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/smoke/fixed_videos \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category smoke \
--detail 11400 \
--save_video True

# ------------------

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/various_doamin/normal \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category normal \
--detail 11400_domain \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/various_doamin/falldown \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category falldown \
--detail 11400_domain \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/various_doamin/fire \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category fire \
--detail 11400_domain \
--save_video True

python yangronim_inference.py \
--video_path /workspace/nas_192/Coupang/various_doamin/smoke \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 13 \
--category smoke \
--detail 11400_domain \
--save_video True


# 0709 =============================
# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0709/5m \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --category [rak]hard_negative \
# --detail 11400_k13_5m \
# --save_video True

# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0709/10m \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --category [rak]hard_negative \
# --detail 11400_k13_10m \
# --save_video True

# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0709/15m \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 1 \
# --category [rak]hard_negative \
# --detail 11400_k13_15m \
# --save_video True

# 0710 =============================

# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0710/5M \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --category [bce]hard_negative_0710 \
# --detail firesmoke_k13_5m \
# --save_video True

# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0710/10M \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --category [bce]hard_negative_0710 \
# --detail firesmoke_k13_10m \
# --save_video True

# python yangronim_inference.py \
# --video_path /workspace/nas_192/Coupang/test_videos_0710/15M \
# --output_path /workspace/nas_192/Coupang/results/sangrak \
# --topk 13 \
# --category [bce]hard_negative_0710 \
# --detail firesmoke_k13_15m \
# --save_video True
