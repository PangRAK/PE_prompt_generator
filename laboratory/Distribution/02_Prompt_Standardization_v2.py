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

CSV columns: ID, class, prompt   (ID is fixed to 0)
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
        "The place is bustling with activity.",
        "The scene appears calm.",
        "The atmosphere looks ordinary.",
        "The environment looks typical.",
        "People are scattered throughout the area.",
        "The location seems busy.",
        "The surroundings look quiet.",
        "Nothing unusual is happening.",
        "The scene shows a normal day.",
        "The space is sparsely occupied.",
        "Daily routines are unfolding.",
    ],
    # Location descriptions
    "place": [
        "It is a warehouse.",
        "It is a parking lot.",
        "It is a plaza.",
        "It is a hallway.",
        "It is a shopping mall.",
        "It is a lobby.",
        "It is an office.",
        "It is a staircase.",
        "It is a restaurant.",
        "It is a kitchen.",
        "It is a hospital ward.",
        "It is a school classroom.",
        "It is a library.",
        "It is a gymnasium.",
        "It is a subway station.",
        "It is an airport terminal.",
        "It is a city street.",
        "It is a public park.",
        "It is a construction site.",
        "It is a server room.",
        "It is a convenience store.",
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
        # "Someone is checking their phone.",
        # "Someone is carrying a bag.",
        # "Someone is holding a coffee cup.",
        # "Someone is waving their hand.",
        # "Someone is looking around.",
        # "Someone is gesturing while talking.",
    ],
    "falldown": [
        "Someone is lying on the floor.",
        "Someone is lying down on the floor.",
        "Someone has fallen onto the ground.",
        "Someone has fallen face-down.",
        "Only the upper body of someone lying down on the ground.",
        "Only the lower body of someone lying down on the ground.",
        "The upper body of a person lying down on the floor.",
        "The legs of a person lying down on the floor.",
    ],
    "fire": [
        "Flames are burning.",
        "A fire is blazing.",
        "The fire is spreading.",
        "A fire has broken out.",
        "Intense flames are shooting up.",
        "Sparks are flying around.",
    ],
    "smoke": [
        "Smoke is rising.",
        "Thick smoke fills the air.",
        "Black smoke is billowing up.",
        "White smoke is spreading.",
        "Dense smoke is filling the area.",
        "Smoke is dispersing into the air.",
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
# normal. Stored with label 0 (normal).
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
        "A red light is turned on.",
        "An orange light is glowing.",
        "A neon sign is flickering.",
        "A sunset is shining through.",
        "Vehicle headlights are shining.",
        "Vehicle tail lights are glowing red.",
        "A lens flare is visible on the camera.",
        "A reflection on the camera lens looks like a flame.",
    ],
    "smoke": [
        "Dust is floating around.",
        "Clouds are drifting by.",
        "Someone is carrying a white plastic bag.",
        "Someone is carrying a white sheet.",
        "Fog is in the air.",
        "The scene looks hazy overall.",
        "The camera lens is dirty.",
        "There are dust smudges on the camera lens.",
        "Someone is spraying water.",
    ],
}

# =============================================================================
# Template applied uniformly to all classes
# =============================================================================
TEMPLATE: str = "{place} {general} {suffix}"


def _build_rows(cls: str, suffix_pool: List[str], label: int) -> List[Tuple[int, str]]:
    pools: List[Iterable[str]] = [
        PREFIX_INFO["place"],
        PREFIX_INFO["general"],
        suffix_pool,
    ]
    rows: List[Tuple[int, str]] = []
    for place, general, suffix in itertools.product(*pools):
        prompt = TEMPLATE.format(place=place, general=general, suffix=suffix)
        rows.append((label, prompt))
    return rows


def generate_for_class(cls: str) -> List[Tuple[int, str]]:
    """Cartesian product (place x general x suffix) for the given class."""
    return _build_rows(cls, SUFFIX_INFO[cls], CLASS_MAP[cls])


def generate_hard_negatives_for_class(cls: str) -> List[Tuple[int, str]]:
    """Hard negatives reuse the same template but draw the suffix from the
    hard-negative pool, and are labeled as normal (0)."""
    if cls not in HARD_NEGATIVE_SUFFIX_INFO:
        return []
    return _build_rows(cls, HARD_NEGATIVE_SUFFIX_INFO[cls], CLASS_MAP["normal"])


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
        writer.writerow(["ID", "class", "prompt"])
        for cls in selected:
            rows = generate_for_class(cls)
            hn_rows = generate_hard_negatives_for_class(cls)
            rows = rows + hn_rows
            if args.dedup:
                seen = set()
                deduped = []
                for label, prompt in rows:
                    if prompt in seen:
                        continue
                    seen.add(prompt)
                    deduped.append((label, prompt))
                rows = deduped
            for label, prompt in rows:
                writer.writerow([args.id, label, prompt])
            hn_note = f" (+{len(hn_rows)} hard-neg as class=0)" if hn_rows else ""
            print(f"[info] {cls:>8s} (class={CLASS_MAP[cls]}): {len(rows)} prompts{hn_note}")
            total += len(rows)

    print(f"[done] wrote {total} rows -> {out_path}")


if __name__ == "__main__":
    main()
