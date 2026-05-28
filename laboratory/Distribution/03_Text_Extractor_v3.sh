#!/usr/bin/env bash
set -euo pipefail

# Run from perception_models (one level up from this script's directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Make perception_models importable so `import core...` resolves
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

python laboratory/03_Text_Extractor_v3.py \
  --csv_path "data/text_features_tuningfree_v3.csv" \
  --output_json "data/text_features_tuningfree_v3.json"
