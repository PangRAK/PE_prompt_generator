#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python "00_BuildImageDir.py" \
  --input-dir /workspace/nas_192/datasets/public/UCF_Crime/organized_videos/Explosion \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/UCF-Explosion \
  --k 1 \
  --min-seconds 5 \
  --max-seconds -1 \
  --jpg-quality 100 \
  --decode-chunk 128 \
  --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil_v2 \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1
  
# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Coupang_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Coupang \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Kumho_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Kumho \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/smart_city_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/smart_city \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Hyundai_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1

# python "00_BuildImageDir.py" \
#   --input-dir /workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Hyundai_v2_Falldown/dataset/falldown \
#   --output-dir //workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai_v2 \
#   --k 3 \
#   --min-seconds 5 \
#   --max-seconds -1 \
#   --jpg-quality 95 \
#   --decode-chunk 128 \
#   --decord-threads 1


# --k                : number of frames per segment (uniform within segment)
# --min-seconds / --max-seconds : duration filter in seconds; -1 disables
# --decode-chunk     : decord get_batch size for random-access decode
# --decord-threads   : per-video decord decoder threads
# Add --no-recursive to scan only the top level of --input-dir
