# Knowledge Distillation: PE-Giant → PE-Small

PE-Core-G14-448 (teacher) 가 가진 텍스트-이미지 유사도 분포를
PE-Core-S16-384 (student) 가 모방하도록 학습시켜, **추론 비용은 작은 모델
수준**이면서도 **Giant에 가까운 분포 품질**을 얻는 것이 목표입니다.

학습 신호:

```
sim_T = teacher.image_feat @ teacher.text_feat^T    (1 x N)
sim_S = student.image_feat @ student.text_feat^T    (1 x N)
```

이 두 분포가 비슷해지도록 두 가지 손실의 가중합을 사용합니다.

1. **Distribution loss** — 프롬프트 CSV의 `class` 별로 prompt 축을 정렬한 뒤
   teacher / student 유사도의 element-wise MSE. 1D Wasserstein-1 거리와 동치.
   카테고리별 손실을 동일 가중치로 평균 → 클래스 불균형에 강함.
2. **Point-wise loss** — 모든 프롬프트 i에 대해 `sim_S[i]` ↦ `sim_T[i]` MSE.

```
loss = λ · dist_loss + (1 − λ) · pointwise_loss
```

`--lambda-mode adaptive` 를 쓰면 매 step에서 두 손실의 크기에 비례해 λ를
자동 조정합니다.

> 모든 스크립트는 작업 디렉토리를 `perception_models/` 루트로 고정하므로,
> 어디서 실행해도 같은 결과를 냅니다.

---

## 파이프라인

```
00_BuildImageDir.py             # 비디오 폴더 → KD 학습용 jpg 디렉토리
        │
        ▼
01_RemoveNearDuplicates.py      # FAISS로 중복(또는 거의 같은) 이미지 제거
        │
        ▼
02_KD_PE_Giant_to_Small.py      # Full finetune KD
02_KD_PE_Giant_to_Small_LoRA.py # LoRA KD (PE-Core-S16-384-splitqkv 필수)
        │
        ▼  (best.pth 또는 best/ LoRA 어뎁터)
03_TuningFree_FullTrain.py      # 학생(full-FT)으로 Distribution-IoU 추론
03_TuningFree_LoRA.py           # 학생(LoRA)으로 Distribution-IoU 추론
03_TuningFree_LoRA_Tiling.py    # 03_TuningFree_LoRA + 3×3 타일링 추론
```

03_* 시리즈는 `../Distribution/01_TuningFree_v2.py` 의 학생 모델 평가 버전으로,
인자와 시각화 옵션이 거의 동일합니다.

---

## 스크립트별 설명

### 00. Build Image Directory (`00_BuildImageDir.py`)

비디오 + 라벨 CSV 폴더에서 KD 학습용 정지 이미지를 만듭니다.

- 입력 폴더의 모든 `.mp4` 를 (재귀적으로) 탐색.
- 같은 stem을 가진 라벨 CSV(`frame`, `<event>...` 컬럼)를 매칭.
- 라벨에 따라 비디오를 *event* / *normal* 연속 구간으로 자른 뒤,
  각 구간에서 `--k` 개의 프레임을 등간격으로 샘플.
- 출력: `<video_stem>__seg<i>_<event|normal>__f<frame>.jpg`

라벨 CSV 스키마는 두 가지를 모두 지원합니다.

```
frame,falldown                                # event는 (≠normal) 컬럼 any > 0
frame,normal,falldown,fire,smoke,smoking
```

```bash
bash 00_BuildImageDir.sh
```

### 01. Remove Near Duplicates (`01_RemoveNearDuplicates.py`)

FAISS 기반 중복 / 거의 동일 이미지 제거. PE-Core-B16-224 로 임베딩을 뽑고
코사인 유사도 > `--threshold` 이면 중복으로 간주합니다.

- `--index flat` : 정확한 IndexFlatIP (수만 ~ 수십만 장)
- `--index ivf`  : 근사 IVFFlat (수백만 장)
- `--action`     : `report` (목록만 기록) / `move` / `delete`

```bash
bash 01_RemoveNearDuplicates.sh
```

> `faiss-cpu` 만 있으면 됩니다 (추출은 GPU, 인덱싱은 CPU).

### 02. Knowledge Distillation Training

두 가지 변형이 있습니다. 둘 다 teacher (G14-448) 는 frozen / eval.

#### `02_KD_PE_Giant_to_Small.py` — Full finetune

- 학생 모델의 모든 파라미터를 학습. PE 공식 finetune 레시피 그대로.
- `--train-target {vision|text|both}` 로 학습할 타워를 선택.
- `--finetune <path.pth>` 로 임의의 시작 체크포인트 로드 가능.

```bash
bash 02_KD_PE_Giant_to_Small.sh
# → runs/full/best.pth
```

#### `02_KD_PE_Giant_to_Small_LoRA.py` — LoRA

- `PEFT` 의 LoRA를 학생 모델의 attention `q_proj` / `k_proj` / `v_proj` 에
  부착. 따라서 학생은 반드시 split-qkv 변형, 즉 **`PE-Core-S16-384-splitqkv`**.
- LoRA 어뎁터만 `runs/<exp>/best/` 디렉토리로 저장 (adapter_config.json,
  adapter_model.safetensors).

```bash
bash 02_KD_PE_Giant_to_Small_LoRA.sh
# → runs/lora_r16_a32_<date>/best/
```

> ※ `PE-Core-S16-384` 와 `-splitqkv` 변형은 본 포크에서 새로 추가된 config 입니다
> (`core/vision_encoder/config.py`). packed `in_proj_weight` 체크포인트를
> 자동으로 split해 로드하므로, Hugging Face의 원본 PE-S16-384 가중치를 그대로
> 사용할 수 있습니다.

공통 학습 인자 (자주 건드리는 것):

| 인자 | 의미 |
| --- | --- |
| `--teacher-model` / `--student-model` | PE config 이름 |
| `--image-dir` | 00 / 01 단계의 결과 디렉토리 |
| `--prompt-csv` | 02_Prompt_Standardization 결과 (class 컬럼 필수) |
| `--train-target` | `vision`(기본) / `text` / `both` |
| `--lambda-mode` | `fixed` (`--lambda-dist`) / `adaptive` |
| `--min-prompts-per-cat` | distribution loss에서 무시할 클래스 최소 prompt 수 |
| `--text-chunk-size` | 텍스트 forward의 마이크로배치 크기 (메모리 절약) |
| `--amp` | mixed-precision |
| `--lora-r`, `--lora-alpha`, `--lora-dropout` | LoRA hyperparam (LoRA 스크립트 전용) |

학습 로그/체크포인트는 `--output-dir` 아래 `tensorboard/`, `best.pth`(또는
`best/`) 로 떨어집니다.

### 03. 학생 모델 평가 (`03_TuningFree_*.py`)

`../Distribution/01_TuningFree_v2.py` 의 모델 부분만 교체한 평가 스크립트입니다.

| 파일 | 모델 |
| --- | --- |
| `03_TuningFree_FullTrain.py` | Full-FT 학생 `.pth` 로드 (`--pth_path`, `--pe_model`) |
| `03_TuningFree_LoRA.py` | 학생 + LoRA 어뎁터 (`--student_model`, `--lora_adapter_path`). 어뎁터 미지정 시 베이스 학생 단독 추론. |
| `03_TuningFree_LoRA_Tiling.py` | LoRA + **3×3 / 50% overlap 타일링**. 한 프레임을 9-batch로 모델에 넣어 각 타일별로 이벤트를 판정하고, 하나라도 이벤트면 그 프레임 전체에 이벤트가 발생한 것으로 본다. |

분포 IoU 알람 로직, `--analysis` / `--display` / `--save_video` 등 출력 옵션은
모두 Distribution 폴더의 `01_TuningFree_v2.py` 와 동일합니다.

```bash
# Full-FT 학생
bash 03_TuningFree_FullTrain.sh

# LoRA 학생
bash 03_TuningFree_LoRA.sh

# LoRA 학생 + 3×3 타일링 (작은 객체 / 원거리 이벤트에 유리)
bash 03_TuningFree_LoRA_Tiling.sh
```

> ⚠️ 학생의 text encoder dim은 teacher와 다릅니다 (S16 → 512 / G14 → 1280).
> `text_json_path` 는 **학생 text encoder로 추출한 JSON** 을 써야 합니다.
> 예: `data/text_features_tuningfree_v2_PEsmall.json`.

---

## 전형적인 한 사이클

```bash
# 1) 학습 이미지 빌드
bash 00_BuildImageDir.sh

# 2) 중복 제거
bash 01_RemoveNearDuplicates.sh

# 3) (선택) 학생용 text feature 추출
#    laboratory/Distribution/03_Text_Extractor_v3.py 의 모델명을
#    PE-Core-S16-384 로 바꿔서 한 번 추출해 둔다.

# 4) LoRA KD 학습
bash 02_KD_PE_Giant_to_Small_LoRA.sh

# 5) 학생 + LoRA 로 분포-IoU zero-shot 추론
bash 03_TuningFree_LoRA.sh

# 6) (옵션) 임계값 sweep
#    laboratory/Distribution/04_FindOptimalThreshold.sh 의 analysis_path 를
#    위 5)의 결과로 바꾸어 실행.
```
