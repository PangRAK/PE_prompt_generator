import itertools
import pandas as pd

# 각 카테고리별 단어 조합 정의
categories = {
    0: {
        "adjs": ["empty","quiet","calm","peaceful","still","static","inactive","plain","undisturbed","serene"],
        "nouns": ["scene","room","hallway","street","environment","background","area","space","corridor","lobby"],
    },
    1: {
        "subjects": ["a person","someone","a child","an elderly person","a man","a woman","an adult","a worker","a visitor","a pedestrian"],
        "verbs": ["falls","trips and falls","collapses","loses balance","stumbles and falls","takes a tumble","slips and falls","drops to the ground","falls suddenly","falls unexpectedly"],
    },
    2: {
        "nouns": ["small fire","flames","blaze","fire outbreak","burning object","fire flare‑up","campfire","building on fire","wildfire","spark"],
        "verbs": ["burns","rages","ignites","spreads","is burning","erupts","smolders","blazes","flares up","roars"],
    },
    3: {
        "nouns": ["light smoke","thick smoke","gray smoke","white smoke","black smoke","smoke rising","smoke plume","smoke cloud","smoke drifting","smoke haze"],
        "verbs": ["rises","billows","drifts","lingers","pours out","emanates","spreads","smothers","wafts","hangs"],
    },
    4: {
        "subjects": ["a person","someone","a man","a woman","an adult","a smoker","a group of people","an elderly person","a teenager","a worker"],
        "actions": ["is smoking","lights a cigarette","puffs on a cigarette","inhales smoke","exhales smoke","holds a cigarette","smokes a cigarette","smokes a pipe","smokes a cigar","takes a drag"],
    },
}

rows = []

# normal (0): adj + noun
for adj, noun in itertools.product(categories[0]["adjs"], categories[0]["nouns"]):
    rows.append((0, f"{adj} {noun}"))

# falldown (1)
for subj, verb in itertools.product(categories[1]["subjects"], categories[1]["verbs"]):
    rows.append((1, f"{subj} {verb}"))

# fire (2)
for noun, verb in itertools.product(categories[2]["nouns"], categories[2]["verbs"]):
    rows.append((2, f"{noun} {verb}"))

# smoke (3)
for noun, verb in itertools.product(categories[3]["nouns"], categories[3]["verbs"]):
    rows.append((3, f"{noun} {verb}"))

# smoking (4)
for subj, action in itertools.product(categories[4]["subjects"], categories[4]["actions"]):
    rows.append((4, f"{subj} {action}"))

# 각 카테고리별로 100개씩만 남기기
final_rows = []
for cls in range(5):
    cls_rows = [r for r in rows if r[0] == cls][:100]
    final_rows.extend(cls_rows)

# DataFrame으로 변환 및 CSV 저장
df = pd.DataFrame(final_rows, columns=["class","prompt"])
df.to_csv("./data/event_prompts.csv", index=False)
print("✔︎ event_prompts.csv 파일이 생성되었습니다. (총", len(df), "행)")
