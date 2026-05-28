#!/usr/bin/env bash

set -euo pipefail

python3 /workspace/sangrak/perception_models/97_prompt_enc.py \
    /workspace/sangrak/perception_models/data/text_features.json \
    --output-json /workspace/sangrak/perception_models/data/text_features_prompt_none.json
