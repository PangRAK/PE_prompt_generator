# Distribution-based Tuning-Free Inference

PE-Core 백본을 **추가 학습 없이** (zero-shot) 사용해 이벤트(쓰러짐 / 화재 /
연기 / 흡연)를 검출하기 위한 실험 코드 모음입니다. 핵심 아이디어는:

> 카테고리별로 미리 만들어 둔 표준화된 프롬프트 집합과 입력 프레임의
> 코사인 유사도 *분포*를 추출하고, normal 카테고리의 유사도 분포와 비교한
> **IoU**(분포 겹침)가 작아질수록 그 프레임에 해당 이벤트가 발생했다고 본다.

단일 top-k 매칭이 아니라 분포 전체를 사용하기 때문에, 프롬프트별 노이즈와
카테고리 간 스케일 차이에 비교적 강하며, 임계값 한 개로 운용할 수 있습니다.

> 모든 스크립트는 어디서 실행하든 동작하도록 자체적으로 작업 디렉토리를
> `perception_models/` 루트로 고정합니다 (`.py` 상단의 `PROJECT_ROOT` 보정 코드).
> 즉, `./` 같은 상대경로 인자는 항상 저장소 루트 기준입니다.

---

## 파이프라인 개요

```
02_Prompt_Standardization_v*.py   # 카테고리별 표준화 프롬프트 CSV 생성
            │
            ▼  (prompts CSV)
03_Text_Extractor_v3.py           # CSV → PE text feature JSON
            │
            ▼  (text features JSON)
01_TuningFree_v2.py               # 영상 추론 + 분포 IoU 알람 + (옵션) analysis CSV
            │
            ▼  (analysis CSV)
04_FindOptimalThreshold.py        # 이벤트별 최적 IoU threshold 탐색
```

`00_Similarity_Mean_Category_based_Scaling.py` 는 분포 IoU가 아닌 카테고리별
평균 유사도 스케일링을 사용한 **이전 버전** 기준선입니다. 신규 실험은 `01_*`
+ `02_*` 조합을 사용하세요.

---

## 스크립트별 설명

### 02. Prompt Standardization — 표준화 프롬프트 생성기

| 파일 | 핵심 차이 |
| --- | --- |
| `02_Prompt_Standardization_v1.py` | Scene info (place / environment / position) × Event info (subject / action / object / verb) 의 Cartesian product. 클래스별 템플릿. |
| `02_Prompt_Standardization_v2.py` | Prefix(`general`, `place`) × Suffix(클래스별 이벤트 문장) 의 `"{place} {general} {suffix}"` 포맷. |
| `02_Prompt_Standardization_v3.py` | v2와 동일 포맷이지만 클래스 내부에 **event=1 / event=0(hard-negative)** 쌍을 같이 생성. `04_FindOptimalThreshold.py` 와 호환되는 `event` 컬럼 포함. |

```bash
# 예시: v2 (현 시점 메인)
bash 02_Prompt_Standardization_v2.sh
# → /workspace/sangrak/perception_models/data/text_features_tuningfree_v2.csv
```

출력 CSV는 `ID, class, prompt` (v1/v2) 또는 `ID, class, event, prompt` (v3)
컬럼을 갖습니다. `class` 매핑: `0=normal, 1=falldown, 2=fire, 3=smoke, 4=smoking`.

### 03. Text Feature Extractor

CSV의 `prompt` 열을 PE CLIP text encoder로 인코딩해 JSON으로 저장합니다.
배치 단위 처리이며 모델명은 코드 상단에서 변경 (`PE-Core-L14-336`,
`PE-Core-G14-448`, `PE-Core-S16-384`).

```bash
bash 03_Text_Extractor_v3.sh
# 또는 직접:
python 03_Text_Extractor_v3.py \
  --csv_path  data/text_features_tuningfree_v2.csv \
  --output_json data/text_features_tuningfree_v2.json
```

> 루트 `text_extractor.py` 와 본질적으로 동일하지만 `event` 컬럼을 함께
> 보존(03_Text_Extractor_v3)한다는 점이 다릅니다.

### 01. Tuning-Free 영상 추론 (`01_TuningFree_v2.py`)

- TensorRT engine (`./model/PE-Core-L14-336.engine`) 으로 프레임 feature를 뽑고,
  CSV/JSON으로부터 로드한 카테고리별 text feature 집합과 코사인 유사도를 계산.
- 카테고리별 유사도 분포를 **mean ± std 구간** 또는 **히스토그램** 으로 표현하고,
  normal 분포와의 **IoU** 를 매 프레임 계산.
- IoU가 `--iou_threshold` 보다 작은 카테고리가 큐(`--queue_size`) 내에서
  `--alarm_duration_threshold` 회 이상 누적되면 **알람**을 발생.

주요 인자:

| 인자 | 의미 |
| --- | --- |
| `--video_path` | 입력 비디오 폴더 |
| `--text_json_path` | `03_Text_Extractor_v3` 결과 JSON |
| `--iou_mode` | `std` (mean±std 구간) 또는 `hist` (히스토그램 면적) |
| `--iou_threshold` | 알람 trigger IoU 임계값 (낮을수록 분포 겹침이 적음 = 이벤트) |
| `--iou_hist_bins` | `hist` 모드일 때 bin 개수 |
| `--queue_size` / `--alarm_duration_threshold` | 디바운싱 큐 길이 / trigger 누적 횟수 |
| `--model_input_fps` | 비디오에서 추출할 FPS |
| `--save_speed` | 저장 영상 속도 배율 (=출력 fps / model_input_fps) |
| `--analysis` | 프레임별 IoU 값을 CSV로 추가 저장 (`04_FindOptimalThreshold` 의 입력) |
| `--display` | 출력 영상 하단에 히스토그램 + (mean, std) whisker 패널을 표시 |
| `--save_video` | 결과 영상을 mp4로 저장 |
| `--split_size` / `--split_k` | 비디오 폴더를 N등분해 K번째 chunk만 처리 (다 GPU 병렬) |

```bash
bash 01_TuningFree_v2.sh
```

`01_TuningFree_v3.py` 는 v2의 마이너 변형으로, sweep 실험용으로 별도 분리되어
있습니다. 새 실험은 v2를 기준으로 시작하면 됩니다.

### 04. Optimal IoU Threshold 탐색

`01_TuningFree_v2.py --analysis` 가 만든 `analysis/<video>.csv` (프레임별
이벤트별 IoU) 와 이벤트별 GT CSV (프레임별 0/1 라벨)를 매칭해, 임계값을
sweep하며 이벤트별 **F1 / precision / recall / accuracy** 최적치를 찾습니다.

규칙:

```
IoU <  threshold  → 알람 (positive prediction)
IoU >= threshold  → 이벤트 아님 (negative prediction)
```

```bash
bash 04_FindOptimalThreshold.sh
# 출력
#   <output>/threshold_sweep_<event>.csv   임계값별 confusion / metric
#   <output>/best_thresholds.json          이벤트별 최적 임계값 요약
```

### 00. Similarity-Mean Category-based Scaling (legacy)

이전 분포 비교 방식의 기준선. 카테고리별 평균 유사도와 threshold (`--event_threshold`)
를 사용하는 단순 규칙입니다. 신규 실험에서는 `01_TuningFree_v2` 가 권장됩니다.

---

## 전형적인 한 사이클

```bash
# 1) 표준화 프롬프트 생성
bash 02_Prompt_Standardization_v2.sh

# 2) PE-L 텍스트 피처 추출
bash 03_Text_Extractor_v3.sh

# 3) IoU 기반 zero-shot 추론 + analysis CSV
bash 01_TuningFree_v2.sh

# 4) 이벤트별 최적 임계값 탐색 (선택)
bash 04_FindOptimalThreshold.sh
```

학습이 일절 없으므로 GPU 1장에서 전 파이프라인이 돌아갑니다.
TensorRT engine은 루트 `download/model_setup.py` 가 자동으로 만들어줍니다.
