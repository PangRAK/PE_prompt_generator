#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=1 python "02_KD_PE_Giant_to_Small.py" \
  --teacher-model PE-Core-G14-448 \
  --student-model PE-Core-S16-384 \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images \
  --prompt-csv /workspace/sangrak/perception_models/data/text_features_tuningfree_v2.csv \
  --output-dir /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full \
  --valid-ratio 0.1 \
  --train-target vision \
  --epochs 100 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 1e-5 \
  --weight-decay 1e-2 \
  --grad-clip 1.0 \
  --amp \
  --seed 42 \
  --lambda-mode fixed \
  --lambda-dist 0.5 \
  --min-prompts-per-cat 2 \
  --log-every 10 \
  --text-chunk-size 256

# --train-target options: vision | text | both
# --finetune <path.pth> : optional, load a starting checkpoint (PE official
#                         repo's downstream finetune convention).
# Loss formula:
#   --lambda-mode fixed    : loss = lambda_dist * dist + (1 - lambda_dist) * point
#   --lambda-mode adaptive : weight each loss by its detached magnitude
#                            proportionally — currently-larger loss pulls more.
#                            --lambda-dist is ignored in this mode.
