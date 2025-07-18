# python coupang_inference.py \
# -v /workspace/nas_192/huggingface_benchmarks_dataset/PIA_Falldown/dataset/falldown \
# -c falldown \
# -d 7000_hf \
# --save_video True

# python coupang_inference.py \
# -v /workspace/nas_192/huggingface_benchmarks_dataset/PIA_Fire/dataset/fire \
# -c fire \
# -d 7000_hf \
# --save_video True

python coupang_inference.py \
--video_path /workspace/nas_192/huggingface_benchmarks_dataset/PIA_Falldown/dataset/falldown \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 7 \
--category [huggingface_benchmarks]falldown \
--detail 12100 \
--save_video True


python coupang_inference.py \
--video_path /workspace/nas_192/huggingface_benchmarks_dataset/PIA_Falldown/dataset/falldown \
--output_path /workspace/nas_192/Coupang/results/sangrak \
--topk 7 \
--category [huggingface_benchmarks]falldown_only \
--detail 12100 \
--save_video True