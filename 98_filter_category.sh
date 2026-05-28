#!/usr/bin/env bash


python /workspace/sangrak/perception_models/98_filter_category.py \
  --input-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred" \
  --output-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred_falldown" \
  --columns "['frame', 'falldown']" 
python /workspace/sangrak/perception_models/98_filter_category.py \
  --input-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred" \
  --output-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred_fire" \
  --columns "['frame', 'fire']" 
python /workspace/sangrak/perception_models/98_filter_category.py \
  --input-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred" \
  --output-dir "/workspace/sangrak/perception_models/results/PE-L-ZS-Dist0.2_GangNam/pred_smoke" \
  --columns "['frame', 'smoke']" 
