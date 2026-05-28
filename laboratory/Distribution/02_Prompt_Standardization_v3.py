#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prefix/Suffix based standardized prompt generator.

- Prefix
    - general : sentences describing usual/normal situations (e.g., "People are walking.")
    - place   : sentences describing the location           (e.g., "It is a factory.")
- Suffix
    - sentences describing each event (class)
    - normal:   ordinary postures such as "Someone is sitting.",
                "Someone is bending their back."
    - falldown: event-specific descriptions such as
                "Someone has collapsed on the ground."

Final prompt format:
    "{place} {general} {suffix}"

For each class, the Cartesian product (place x general x suffix) is generated.

Class label mapping:
    normal   -> 0
    falldown -> 1
    fire     -> 2
    smoke    -> 3
    smoking  -> 4

Event label mapping (per class):
    event prompts          -> event = 1   (the target event itself)
    hard-negative prompts  -> event = 0   (normal counterpart of the event)
    normal class           -> event = 0   (always)

Each event is now organized as a pair:
    (event prompts with event=1)  vs.  (hard-negative prompts with event=0)
both sharing the same `class` value.

CSV columns: ID, class, event, prompt   (ID is fixed to 0)
"""

import argparse
import csv
import itertools
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

CLASS_MAP = {
    "normal":   0,
    "falldown": 1,
    "fire":     2,
    "smoke":    3,
    "smoking":  4,
}

# =============================================================================
# PREFIX  --  general/place sentences shared across all classes
# =============================================================================
PREFIX_INFO: Dict[str, List[str]] = {
    # General scene / atmosphere / crowd density
    "general": [
        "The area is crowded with people.",
        "The area is mostly empty.",
        "Only a few people are visible.",
        "No one is around.",
        "The scene appears calm.",
        "The atmosphere looks ordinary.",
        "People are scattered throughout the area.",
        "The surroundings look quiet.",
        "Daily routines are unfolding.",
        "A fire extinguisher is present.",
        "The lights are turned on inside the room.",
        "It is nighttime with dim lighting.",
        "People are walking through the area.",
        "A worker is working.",
        "A worker is assembling parts.",
        "A worker is focused on their job.",
        "Workers are working together.",
    ],
    # Location descriptions
    "place": [
        "It is a factory.",
        "It is a parking lot.",
        "It is a plaza.",
        "It is a shopping mall.",
        "It is a lobby.",
        "It is an office.",
        "It is a staircase.",
        "It is a restaurant.",
        "It is a hospital ward.",
        "It is a school classroom.",
        "It is a gymnasium.",
        "It is a subway station.",
        "It is a city street.",
        "It is a construction site.",
        "It is a server room.",
        "It is a gas station.",
        "It is a public restroom.",
        "It is a rooftop.",
        "It is a basement.",
    ],
}

# =============================================================================
# SUFFIX  --  per-class event descriptions
# =============================================================================
SUFFIX_INFO: Dict[str, List[str]] = {
    "normal": [
        "",
        # "Someone is running.",
        # "Someone is on the phone.",
        # "Someone is leaning against a wall.",
        # "Someone is carrying a bag.",
        # "Someone is holding a coffee cup.",
        # "Someone is waving their hand.",
        # "Someone is looking around.",
        # "Someone is gesturing while talking.",
        # "A worker is working.",
        # "A worker is operating a machine.",
        # "A worker is performing their task.",
        # "A worker is inspecting equipment.",
        # "A worker is carrying tools.",
        # "A worker is assembling parts.",
        # "Workers are working together.",
        # "A worker is wearing a safety helmet.",
        # "A worker is focused on their job.",
    ],
    "falldown": [
        "Someone is lying on the floor.",
        "Someone is lying down on the floor.",
        "Only the upper body of someone lying down on the ground.",
        "Only the lower body of someone lying down on the ground.",
        "The upper body of a person lying down on the floor.",
        "The legs of a person lying down on the floor.",
        "A person has collapsed on the ground.",
        "Sprawled across the floor, a worker remains motionless.",
        "A body lies face-up on the pavement.",
    ],
    "fire": [
        "Flames are burning.",
        "A fire is blazing.",
        "The fire is spreading.",
        "A fire has broken out.",
        "Intense flames are shooting up.",
        "Sparks are flying around.",
        "A campfire is burning with stacked logs.",
        "A candle flame is flickering on the table.",
        "A trash can is engulfed in flames.",
        "Tongues of flame leap from a burning structure.",
        "The kitchen stove has caught fire.",
        "A roaring blaze engulfs a pile of wood.",
    ],
    "smoke": [
        "Smoke is rising.",
        "Thick smoke fills the air.",
        "Black smoke is billowing up.",
        "White smoke is billowing up.",
        "Dense smoke is filling the area.",
        "Smoke is dispersing into the air.",
        "Smoke is rising from a campfire.",
        "Smoke is pouring out of a chimney.",
        "Smoke is rising from a cooking grill.",
        "A column of smoke towers above the rooftop.",
        "Plumes of smoke swirl up from burning leaves.",
        "Choking fumes pour from a smoldering pile.",
    ],
    "smoking": [
        "Someone is smoking a cigarette.",
        "Someone is lighting a cigarette.",
        "Someone is exhaling cigarette smoke.",
        "Someone is holding a cigarette in their hand.",
    ],
}

# =============================================================================
# HARD NEGATIVE SUFFIX  --  visually similar to the target event but actually
# normal. Stored with the same `class` as the target event but event=0.
# =============================================================================
HARD_NEGATIVE_SUFFIX_INFO: Dict[str, List[str]] = {
    "falldown": [
        "Someone is sitting on a chair.",
        "Someone is squatting down.",
        "Someone is bending their back.",
        "Someone is sitting on the floor.",
        "Someone is kneeling.",
    ],
    "fire": [
        "An orange light is glowing.",
        "A neon sign is flickering.",
        "A sunset is shining through.",
        "Vehicle tail lights are glowing red.",
        "A lens flare is visible on the camera.",
        "A reflection on the camera lens looks like a flame.",
        "A red flag is fluttering in the wind.",
        "An LED screen is displaying flame imagery.",
        "Red stage lights are illuminating the area.",
    ],
    "smoke": [
        "Dust is floating around.",
        "Clouds are drifting by.",
        "Someone is carrying a white plastic bag.",
        "Fog is in the air.",
        "There are dust smudges on the camera lens.",
        "Someone is spraying water.",
        "Water mist is being sprayed by someone.",
        "Steam is rising from a boiling pot.",
        "Breath is visible in the cold winter air.",
        "Flour is dispersing in the air.",
    ],
}

# =============================================================================
# Template applied uniformly to all classes
# =============================================================================
TEMPLATE: str = "{place} {general} {suffix}"


def _build_rows(
    suffix_pool: List[str],
    class_label: int,
    event_label: int,
) -> List[Tuple[int, int, str]]:
    pools: List[Iterable[str]] = [
        PREFIX_INFO["place"],
        PREFIX_INFO["general"],
        suffix_pool,
    ]
    rows: List[Tuple[int, int, str]] = []
    for place, general, suffix in itertools.product(*pools):
        prompt = TEMPLATE.format(place=place, general=general, suffix=suffix)
        rows.append((class_label, event_label, prompt))
    return rows


def generate_for_class(cls: str) -> List[Tuple[int, int, str]]:
    """Cartesian product (place x general x suffix) for the given class.

    For the `normal` class, event=0. For every other class (the event itself),
    event=1.
    """
    class_label = CLASS_MAP[cls]
    event_label = 0 if cls == "normal" else 1
    return _build_rows(SUFFIX_INFO[cls], class_label, event_label)


def generate_hard_negatives_for_class(cls: str) -> List[Tuple[int, int, str]]:
    """Hard negatives share the same `class` as the target event but are
    labeled event=0 (normal counterpart of that event)."""
    if cls not in HARD_NEGATIVE_SUFFIX_INFO:
        return []
    return _build_rows(HARD_NEGATIVE_SUFFIX_INFO[cls], CLASS_MAP[cls], 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standardized prompts CSV")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument(
        "--classes",
        default="normal,falldown,fire,smoke,smoking",
        help="Comma-separated class names to generate (default: all)",
    )
    parser.add_argument("--id", type=int, default=0, help="Fixed ID column value (default: 0)")
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Drop duplicate prompts within each class",
    )
    args = parser.parse_args()

    selected = [c.strip() for c in args.classes.split(",") if c.strip()]
    unknown = [c for c in selected if c not in CLASS_MAP]
    if unknown:
        raise SystemExit(f"unknown class names: {unknown}. valid: {list(CLASS_MAP)}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "class", "event", "prompt"])
        for cls in selected:
            rows = generate_for_class(cls)
            hn_rows = generate_hard_negatives_for_class(cls)
            rows = rows + hn_rows
            if args.dedup:
                seen = set()
                deduped = []
                for class_label, event_label, prompt in rows:
                    if prompt in seen:
                        continue
                    seen.add(prompt)
                    deduped.append((class_label, event_label, prompt))
                rows = deduped
            for class_label, event_label, prompt in rows:
                writer.writerow([args.id, class_label, event_label, prompt])
            hn_note = (
                f" (+{len(hn_rows)} hard-neg as class={CLASS_MAP[cls]}, event=0)"
                if hn_rows else ""
            )
            print(f"[info] {cls:>8s} (class={CLASS_MAP[cls]}): {len(rows)} prompts{hn_note}")
            total += len(rows)

    print(f"[done] wrote {total} rows -> {out_path}")


if __name__ == "__main__":
    main()
