#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=0 python "02_KD_PE_Giant_to_Small_LoRA.py" \
  --teacher-model PE-Core-G14-448 \
  --student-model PE-Core-S16-384-splitqkv \
  --image-dir /workspace/sangrak/01-NAS-sangrak/01_Dataset/02_PE-KD/images \
  --prompt-csv /workspace/sangrak/perception_models/data/text_features_tuningfree_v2.csv \
  --output-dir /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/lora_r16_a32_20260521 \
  --train-target vision \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.0 \
  --epochs 100 \
  --batch-size 32 \
  --num-workers 4 \
  --lr 1e-4 \
  --weight-decay 1e-2 \
  --grad-clip 1.0 \
  --amp \
  --seed 42 \
  --valid-ratio 0.1 \
  --lambda-mode fixed \
  --lambda-dist 0.5 \
  --min-prompts-per-cat 2 \
  --log-every 10 \
  --text-chunk-size 256

# --train-target options: vision | text | both
# Loss formula:
#   --lambda-mode fixed    : loss = lambda_dist * dist + (1 - lambda_dist) * point
#   --lambda-mode adaptive : weight each loss by its detached magnitude
#                            proportionally — currently-larger loss pulls more.
#                            --lambda-dist is ignored in this mode.
