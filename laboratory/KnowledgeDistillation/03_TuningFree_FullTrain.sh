#!/usr/bin/env bash
# 데이터 분석 + IoU 기반 알림용 실행 스크립트
# - 알림 UI: IoU < threshold 인 카테고리가 큐 임계 이상 누적되면 빨간 테두리 + ALARM 텍스트
# - --display 지정 시: 출력 영상 하단에 카테고리별 유사도 비율 히스토그램 + (mean, std) 휘스커 + normal과의 std 겹침 띠 패널 추가
# - iou_mode: 'std'(기본) = 평균±표준편차 구간 IoU,  'hist' = 히스토그램 면적 IoU
# - save_speed: 저장 영상 재생 속도 배율 (output fps = model_input_fps * save_speed)
#       · save_speed=1, model_input_fps=2 → 1초당 2 frame (원본과 동일 시간 흐름)
#       · save_speed=2, model_input_fps=2 → 1초당 4 frame (2배속 재생)
#
# 이 스크립트는 어디서 실행하든(perception_models/ 또는 laboratory/) 동작하도록
# 자기 자신이 위치한 디렉토리에 있는 파이썬 파일을 절대경로로 호출한다.
# (파이썬 파일 내부에서 작업 디렉토리를 perception_models 루트로 자동 변경)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"



# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_v2_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Soil_v2 \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/PIA_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail PIA \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Kumho_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Kumho \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/ABB_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail ABB \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Coupang_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Coupang \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/DTRO_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail DTRO \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/GangNam_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail GangNam \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Hyundai_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Hyundai \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Innodep_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Innodep \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/KISA_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail KISA \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/KhonKaen_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail KhonKaen \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Soil_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Soil \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \


CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
--video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/UGO_Falldown/dataset/falldown" \
--output_path /workspace/sangrak/perception_models/results \
--text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
--pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
--pe_model PE-Core-S16-384 \
--queue_size 5 \
--alarm_duration_threshold 3 \
--model_input_fps 2 \
--save_speed 8 \
--split_size 1 \
--split_k 1 \
--category PE-S-FT-Dist0.3 \
--detail UGO \
--iou_threshold 0.3 \
--iou_mode hist \
--iou_hist_bins 80 \
--analysis \
--display \
# --save_video \


# CUDA_VISIBLE_DEVICES=1 python "${SCRIPT_DIR}/03_TuningFree_FullTrain.py" \
# --video_path "/workspace/PoC_banchmark/huggingface_benchmarks_dataset/Leaderboard_bench/Yonsei_Falldown/dataset/falldown" \
# --output_path /workspace/sangrak/perception_models/results \
# --text_json_path /workspace/sangrak/perception_models/data/text_features_tuningfree_v2_PEsmall.json \
# --pth_path /workspace/sangrak/perception_models/laboratory/KnowledgeDistillation/runs/full/best.pth \
# --pe_model PE-Core-S16-384 \
# --queue_size 5 \
# --alarm_duration_threshold 3 \
# --model_input_fps 2 \
# --save_speed 8 \
# --split_size 1 \
# --split_k 1 \
# --category PE-S-FT-Dist0.3 \
# --detail Yonsei \
# --iou_threshold 0.3 \
# --iou_mode hist \
# --iou_hist_bins 80 \
# --analysis \
# --display \
# # --save_video \
