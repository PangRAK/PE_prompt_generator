#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python "02_Prompt_Standardization_v1.py" \
  --output /workspace/sangrak/perception_models/data/text_features_standardized.csv \
  --classes normal,falldown,fire,smoke \
  --id 0

#   --classes normal,falldown,fire,smoke,smoking \