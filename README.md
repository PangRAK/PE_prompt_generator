# Perception Models — Sangrak Fork

Meta AI Research의 [Perception Encoder (PE)](https://github.com/facebookresearch/perception_models)
백본을 사내 이벤트 검출(쓰러짐 / 화재 / 연기 / 흡연 등) 파이프라인에 맞춰
확장한 포크 저장소입니다. 다음 4가지 갈래로 구성되어 있습니다.

1. **루트의 추론 스크립트** — Zero-Shot 영상 추론 (PyTorch & TensorRT engine)
2. **텍스트 피처 추출 / 후처리 유틸** — 프롬프트 CSV → text feature JSON 변환,
   카테고리 필터링, 평가 스크립트
3. **`laboratory/Distribution/`** — 카테고리별 유사도 분포(IoU) 기반의
   Tuning-Free 추론 실험 코드
4. **`laboratory/KnowledgeDistillation/`** — PE-Giant(teacher) → PE-Small(student)
   지식 증류 학습 + 학생 모델 평가 코드

각 `laboratory/` 하위 폴더에 별도의 README가 있습니다.

---

## Environment

본 저장소가 검증된 환경:

- **Python**: 3.11
- **PyTorch**: 2.5.1 (+cu121)
- **CUDA**: 12.1 (cuDNN 9.x)
- **TensorRT**: 10.8.x (engine path를 쓰는 경우만 필요)
- **OS**: Linux 5.15.0 (x86_64)
- **GPU**: NVIDIA RTX A5000 (24 GB) 이상 권장. PE-Giant 학습은 더 큰 메모리 필요.

### 필요한 라이브러리

`/workspace/sangrak/perception_models` 의 코드가 실제로 import 하는 것만
정리했습니다. (PE upstream 의 `requirements.txt` 에 들어있는 학습 평가용
패키지들 — `lm-eval`, `wandb`, `viztracer`, `omegaconf`, `tiktoken`,
`sacrebleu`, `rouge-score`, `pycocoevalcap`, `webdataset`, `datatrove`,
`torchdata`, `torchcodec`, `pynvml`, `orjson`, `msgspec`, `pyahocorasick`,
`blobfile`, `sentencepiece` 등 — 은 본 저장소에서는 사용하지 않으므로
설치 불필요.)

| 용도 | 패키지 | 어디서 쓰이나 |
| --- | --- | --- |
| Deep learning core | `torch==2.5.1`, `torchvision` | 전 영역 |
| PE backbone 구성 | `huggingface_hub`, `timm`, `einops`, `ftfy`, `regex` | `core/vision_encoder/*` |
| 이미지 / 비디오 I/O | `opencv-python`, `pillow`, `numpy` | 모든 inference 스크립트 |
| 표 / CSV | `pandas` | text feature 추출, eval, KD 학습 |
| TRT engine 경로 | `tensorrt`, `gdown` | `coupang_inference_with_engine.py`, `download/model_setup.py`, `laboratory/Distribution/01_TuningFree_v2.py` |
| KD 학습 (Full / LoRA) | `peft`, `tensorboard`, `tqdm` | `laboratory/KnowledgeDistillation/02_*.py` |
| 중복 이미지 제거 | `faiss-cpu` | `laboratory/KnowledgeDistillation/01_RemoveNearDuplicates.py` |
| KD 데이터 빌드 | `decord` | `laboratory/KnowledgeDistillation/00_BuildImageDir.py` |
| **(선택)** 사내 모듈 | `pia_ai_package` | `coupang_inference.py` (legacy PyTorch 경로) **에서만** |

## Installation

```bash
# 1) 저장소 클론
git clone <this-repo-url> perception_models
cd perception_models

# 2) 본 저장소 설치 (setup.py / requirements.txt 사용 안 함 — upstream PE 학습용 의존성 포함)
pip install -e . --no-deps

# 3) PE backbone + 추론에 필요한 최소 의존성
pip install \
  "torch==2.5.1" "torchvision" \
  huggingface_hub timm einops ftfy regex \
  opencv-python pillow numpy pandas tqdm

# 4) TRT engine 추론을 쓸 때만
pip install tensorrt gdown

# 5) KD / LoRA 학습 / 평가를 쓸 때만
pip install peft tensorboard

# 6) 중복 이미지 제거 (laboratory/KnowledgeDistillation/01_RemoveNearDuplicates.py)
pip install faiss-cpu

# 7) KD 학습용 이미지 빌드 (laboratory/KnowledgeDistillation/00_BuildImageDir.py)
pip install decord

# 8) (선택) 사내 공통 패키지 — legacy `coupang_inference.py` 를 쓸 때만
git clone https://github.com/TeamPIA/Package-Common-AI-pia_ai_package.git
pip install -e ./Package-Common-AI-pia_ai_package
```

> `tensorrt` 는 시스템 CUDA 버전과 wheel이 맞아야 합니다.
> CUDA 12.x + Python 3.11 환경에서는 `pip install tensorrt` 만으로 보통 설치되며,
> 안 될 때는 NVIDIA `nvidia-pyindex` → `nvidia-tensorrt` 경로를 사용하세요.
> 본 저장소에서는 `pycuda` 를 사용하지 않습니다 (모든 GPU↔TRT I/O 는
> `utils/trt_load.py` / `utils/trt_utils.py` 가 torch tensor + TRT v3 API로 처리).

### 모델 다운로드

`coupang_inference_with_engine.py` 또는 `laboratory/KnowledgeDistillation/03_TuningFree_*.py`
를 처음 실행하면 `download/model_setup.py` 가 다음을 자동 수행합니다.

1. `./model/PE-Core-L14-336.onnx` 가 없으면 Google Drive에서 다운로드 (`gdown`).
2. `./model/PE-Core-L14-336.engine` 가 없으면 `utils/trt_export.py` 로 TRT 엔진 빌드.

수동으로도 같은 결과를 얻을 수 있습니다.

```bash
python download/model_setup.py
```

---

## 주요 스크립트

루트의 스크립트는 모두 `*.py` + 동명의 `*.sh` 페어로 제공되어 자주 쓰는 인자가
shell script에 박혀 있습니다. 사용 예시는 각 `.sh` 파일을 참고하세요.

### 1. Zero-Shot 영상 추론

| 파일 | 설명 |
| --- | --- |
| `coupang_inference.py` / `run.sh` | PE-Core(PyTorch + `pia_ai_package`) 기반 영상 추론 |
| `coupang_inference_with_engine.py` / `run_engine.sh` | TensorRT engine 기반 영상 추론 (ROI mask, multi-process split 지원) |

```bash
# PyTorch 경로
python coupang_inference.py \
  --video_path <video folder> \
  --output_path ./results \
  --topk 7 \
  --queue_size 4 \
  --alarm_duration_threshold 2 \
  --model_input_fps 2 \
  --category Falldown \
  --detail prompt_v1 \
  --save_video

# TensorRT engine 경로
python coupang_inference_with_engine.py \
  --video_path <video folder> \
  --output_path ./results \
  --topk 13 \
  --queue_size 5 \
  --alarm_duration_threshold 3 \
  --model_input_fps 2 \
  --save_speed 2 \
  --text_json_path ./data/text_features_Soil1st.json \
  --category Soil \
  --detail 1st \
  --save_video
```

`--split_size N --split_k K` 옵션으로 동일 비디오 폴더를 N등분해 K번째 chunk만
처리할 수 있어 GPU 여러 장에서 병렬 추론이 가능합니다.

### 2. 텍스트 피처 추출 / 후처리

| 파일 | 설명 |
| --- | --- |
| `text_extractor.py` / `text_extractor.sh` | 프롬프트 CSV → PE text feature JSON (모델명 선택 가능: `PE-Core-S16-384`, `PE-Core-L14-336`, `PE-Core-G14-448`) |
| `97_prompt_enc.py` / `97_prompt_enc.sh` | 기존 text feature JSON 안의 `prompt` 필드를 일괄 `null` 처리 (배포용 경량화) |
| `98_filter_category.py` / `98_filter_category.sh` | 추론 결과 CSV 폴더에서 특정 카테고리 컬럼만 남기는 후처리 |
| `96_evaluation.py` / `96_evaluation.sh` | pred CSV vs GT CSV 매칭하여 frame-level F1 / precision / recall / accuracy 계산 |
| `run_evaluation.py` | video-level eval result CSV(`eval_result` 컬럼) → 요약 통계 |

### 3. Laboratory (실험 코드)

- [`laboratory/Distribution/`](laboratory/Distribution/README.md) —
  카테고리별 유사도 분포 IoU 기반 Tuning-Free 추론, 표준화 프롬프트 생성기,
  최적 IoU threshold 탐색
- [`laboratory/KnowledgeDistillation/`](laboratory/KnowledgeDistillation/README.md) —
  KD 학습용 이미지 데이터셋 빌드, 중복 제거(FAISS), Giant→Small KD (Full / LoRA),
  학생 모델 평가 (LoRA, 3×3 Tiling)

---

## 디렉토리 구조 (요약)

```
perception_models/
├── core/                          # PE 백본 (facebookresearch/perception_models)
│   └── vision_encoder/
│       ├── pe.py                  # PE-Core-S/B/L/G + split_qkv ckpt 호환
│       └── config.py              # PE-Core-S16-384 / -splitqkv config 추가
├── apps/                          # 원본 PE 저장소의 PLM/PE 데모 앱
├── download/                      # ONNX → TRT 엔진 자동 빌드 (gdown)
├── utils/
│   ├── utils.py                   # video I/O, drawing, post-processing
│   ├── trt_export.py              # ONNX → TensorRT engine 변환
│   ├── trt_load.py                # TRT inference wrapper
│   └── trt_utils.py               # GPU preprocessing
├── data/                          # 프롬프트 CSV / text feature JSON
├── model/                         # PE-Core-L14-336.onnx / .engine
├── results/                       # 추론 결과 (gitignore)
├── laboratory/
│   ├── Distribution/              # 카테고리 분포 기반 추론 실험
│   └── KnowledgeDistillation/     # PE Giant→Small KD 실험
├── coupang_inference.py           # legacy PyTorch (pia_ai_package) 경로
├── coupang_inference_with_engine.py  # TRT engine 경로
├── text_extractor.py              # CSV → text feature JSON
├── 96_evaluation.py               # frame-level eval
├── 97_prompt_enc.py               # JSON prompt 필드 비우기
├── 98_filter_category.py          # 카테고리 필터링
└── run*.sh                        # 자주 쓰는 인자가 박힌 실행 스크립트
```

---

## 변경점 vs upstream `facebookresearch/perception_models`

- `core/vision_encoder/config.py`
  - **PE-Core-S16-384** 설정 추가 (PE 공식엔 PE-Core-S16-384가 정의돼 있지 않음).
  - **PE-Core-S16-384-splitqkv** 구조형 변형 추가 (가중치는 동일, attention의
    `q_proj` / `k_proj` / `v_proj` 가 분리됨 → PEFT LoRA target 지정용).
- `core/vision_encoder/pe.py`
  - `split_qkv=True` 블록을 위한 packed `in_proj_weight` → q/k/v 자동 변환 로직 추가.
- `coupang_inference.py` + 신규 `coupang_inference_with_engine.py`
  - ROI polygon mask, multi-process split, TRT engine 통합.
- `laboratory/` 디렉토리 (전부 신규).

원본 PE 라이선스는 `LICENSE.PE` / `LICENSE.PLM` 을 따릅니다.
