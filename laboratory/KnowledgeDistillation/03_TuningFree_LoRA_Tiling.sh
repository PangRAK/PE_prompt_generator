#!/usr/bin/env bash
# 01_TuningFree_v2.sh 의 KD-LoRA 버전.
# - TRT engine 대신 PE PyTorch CLIP 학생 모델 + (옵션) LoRA 어뎁터를 사용한다.
# - --lora_adapter_path 를 지정하지 않으면 LoRA 없이 베이스 student_model 로만 추론한다.
# - 텍스트 피처는 01_TuningFree_v2.sh 와 동일하게 사전 추출된 JSON 을 그대로 사용한다.
#   (사용자가 학생 모델 text encoder 임베딩 차원과 일치하게 미리 추출해 둘 것)
#
# 이 스크립트는 어디서 실행하든(perception_models/ 또는 laboratory/) 동작하도록
# 자기 자신이 위치한 디렉토리의 파이썬 파일을 절대경로로 호출한다.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# === KD 결과 LoRA 어뎁터 경로 ===
# LoRA 없이 베이스 학생 모델만 평가하려면 --lora_adapter_path 라인을 통째로 제거하면 된다.
# LORA_DIR="/workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/lora_r8_a16_20260521/best"
LORA_DIR="/workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/lora_r16_a32_20260521/best"


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Soil_v2 \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/PIA_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail PIA \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Kumho_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Kumho \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/ABB_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail ABB \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Coupang_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Coupang \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/DTRO_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail DTRO \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/GangNam_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail GangNam \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Hyundai_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Hyundai \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Innodep_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Innodep \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/KISA_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail KISA \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
--video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/KhonKaen_Falldown/dataset/falldown" \
--output_path /workspace/sangrak/perception_models/results \
--student_model PE-Core-S16-384-splitqkv \
--text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--save_speed 8 \
--split_size 1 \
--split_k 1 \
--category PE-S-LR8-Tiling3x3-Dist0.2 \
--detail KhonKaen \
--iou_threshold 0.2 \
--iou_mode hist \
--iou_hist_bins 80 \
--analysis \
--display \
--lora_adapter_path "${LORA_DIR}" \
# --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Soil \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/UGO_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail UGO \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_LoRA_Tiling.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Yonsei_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --student_model PE-Core-S16-384-splitqkv \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-LR8-Tiling3x3-Dist0.2 \
# --detail Yonsei \
# --iou_threshold 0.2 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# --lora_adapter_path "${LORA_DIR}" \
# # --save_video \
