#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil_v2 \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil_v2 \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Soil \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Coupang \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Coupang \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Kumho \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Kumho \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/smart_city \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/smart_city \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

CUDA_VISIBLE_DEVICES=1 python "01_RemoveNearDuplicates.py" \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai_v2 \
  --output-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images/Hyundai_v2 \
  --model PE-Core-B16-224 \
  --batch-size 256 \
  --num-workers 8 \
  --index flat \
  --nlist 4096 \
  --nprobe 32 \
  --topk 20 \
  --search-batch 4096 \
  --threshold 0.98 \
  --action delete \
  --duplicates-dir /workspace/sangrak/perception_models/data/kd_images_duplicates

# --action options:
#   report  : write kept.txt / removed.txt only (no on-disk change)
#   move    : move duplicates into --duplicates-dir (preserves relative path)
#   delete  : permanently unlink duplicate files
#
# --index options:
#   flat : exact IndexFlatIP (recommended up to a few hundred thousand images)
#   ivf  : approximate IVFFlat (much faster on millions of images;
#          recall controlled by --nprobe)
#
# Tune --threshold (cosine sim) between ~0.90 (aggressive) and ~0.98 (strict).
# Add --no-amp if you suspect AMP is hurting recall.
