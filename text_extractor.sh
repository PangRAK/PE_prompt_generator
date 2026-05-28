#!/bin/bash

python /workspace/sangrak/perception_models/text_extractor.py \
    --csv_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2.csv \
    --output_json /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEgiant.json \
    --batch_size 1000 \
    --model_name PE-Core-G14-448

# PE-Core-S16-384, PE-Core-L14-336, PE-Core-G14-448