import pandas as pd
from pathlib import Path

# 입력 / 출력 경로
INPUT_CSV = Path("/workspace/sangrak/perception_models/other_task/pe-lang/place_captions_1000.csv")
OUTPUT_CSV = Path("./results/place_captions_no_people.csv")
# OUTPUT_CSV = Path("/workspace/nas_192/Coupang/prompt/prompt_aug_v0_7_ktr_smoke.csv")

# suffixes 정의
suffixes = {
    0: [
        ", with background only.",
        ", with a animal",
        ", with a something",
        ", with no target objects",
    ],
    5: [
        ", with a person.",
        ", with a man.",
        ", with a woman.",
    ],
    6: [
        ", with a car.",
        ", with a bus.",
        ", with a truck.",
    ],
    # 6: [
    # ]
}
# suffixes = {
#     0: [
#         ", bending down to pick something up.",
#         ", sitting calmly.",
#         ", crouching down.",
#         ", holding a traffic baton.",
#         ", shaking a bag.",
#         ", holding a phone in hand.",
#         ", with no one around.",
#         ", with the area completely empty.",
#         ", arranged with supplies.",
#         ", speaking on a cellphone.",
#         ", holding something in hand.",
#         ", carrying an object.",
#         ", touching the face.",
#         ", touching a helmet buckle.",
#         ", as workers stand and check something on a device.",
#         ", with several workers wearing safety helmets and vests.",
#         ", welding with sparks flying.",
#         ", with workers actively working.",
#         ", with a extinguisher present.",
#         ", with a fire truck present.",
#         # ", with the fire being extinguished."
#         # ", as firefighters spray water.",
#         # ", moving normally in the scene.",
#     ],
#     # 1: [
#     #     ", lying curled up",
#     #     ", lying forward.",
#     #     ", lying backward."
#     # ],
#     # 2: [
#     #     ", surrounded by fire.",
#     #     ", while fire rages in the background.",
#     #     ", lighting a fire with a butane torch."
#     #     ", with a campfire burning.",
#     #     ", with a small campfire present."
#     # ],
#     3: [
#         ", with smoke rising all around.",
#         ", surrounded by heavy smoke.",
#         ", with steam rising into the air.",
#         ", with exhaust fumes spreading around.",
#     ]
# }

def augment_prompts(input_csv: Path, output_csv: Path, suffixes: dict):
    # 원본 데이터 로드
    df = pd.read_csv(input_csv)

    augmented_rows = []

    # ID를 0부터 n까지 재설정
    df = df.reset_index(drop=True)
    df["ID"] = df.index

    for _, row in df.iterrows():
        base_id = row["ID"]
        base_prompt = row["prompt"]
        
        # 마지막 문자가 '.'이면 제거
        if base_prompt.endswith("."):
            base_prompt = base_prompt[:-1]
        if base_prompt.endswith(","):
            base_prompt = base_prompt[:-1]

        # 각 suffix 그룹마다 증강 생성
        for cls, suf_list in suffixes.items():
            for suf in suf_list:
                augmented_rows.append({
                    "ID": base_id,       # 원본 ID 유지
                    "class": cls,        # suffixes key를 class로 지정
                    "prompt": base_prompt + suf
                })

    # 새로운 DataFrame 생성
    aug_df = pd.DataFrame(augmented_rows)

    # 저장
    aug_df.to_csv(output_csv, index=False, encoding="cp1252")
    print(f"증강된 CSV 저장 완료: {output_csv}")

if __name__ == "__main__":
    augment_prompts(INPUT_CSV, OUTPUT_CSV, suffixes)