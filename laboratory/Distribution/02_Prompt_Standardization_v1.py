#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Standardized prompt generator for action/scene classification.

Generates English prompts by combining keyword dictionaries:
  - Scene info:  place, environment, position  (global picture context)
  - Event info:  subject / action / object / verb    (what / what event)

Each class has its own keyword pools and a sentence template that arranges
the keywords in natural English word order. The Cartesian product of the
pools is iterated, so the total number of prompts per class equals the
product of the sizes of the pools used by that class's template.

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
# Scene info  --  global context shared across event classes
# =============================================================================
SCENE_INFO: Dict[str, List[str]] = {
    "place": [
        "warehouse", "parking lot", "plaza", "square", "market",
        "lobby", "conference hall", "main hall", "shopping mall", "storage room",
    ],
    "environment": [
        "in daylight", "at night", "in a dark environment", "in a bright environment",
    ],
    "position": [
        "in the center of the frame",
        "at the bottom of the frame",
        "at the top of the frame",
        "on the left side of the frame",
        "on the right side of the frame",
        "in the lower-left corner of the frame",
        "in the upper-left corner of the frame",
        "in the lower-right corner of the frame",
        "in the upper-right corner of the frame",
    ],
}

# =============================================================================
# Event info  --  per-class subject / action / object / verb pools
# =============================================================================
EVENT_INFO: Dict[str, Dict[str, List[str]]] = {
    "normal": {
        "subject": [
            "A worker", "A child", "A man", "A woman",
            "An elderly person", "Someone", "A pedestrian",
            "Only the upper body",
            "Only the lower body",
            "A partial body",
            "Partially out of frame",
        ],
        "action": [
            "is walking through a hallway",
            "is standing still",
            "is leaning against a wall",
        ],
    },
    "falldown": {
        "subject": [
            "A worker", "A child", "A man", "A woman",
            "An elderly person", "Someone", "A pedestrian",
            "Only the upper body",
            "Only the lower body",
            "A partial body",
            "Partially out of frame",
        ],
        "action": [
            "is lying on the ground",
            "is collapsed on the floor",
            "is fallen onto the ground",
            "has dropped to the floor",
        ],
    },
    "fire": {
        "object": ["A fire", "A flame", "A torch", "A campfire", "A bonfire", "A furnace fire"],
        "verb": [
            "blazes", "flickers", "glows", "burns",
            "rages", "crackles", "spreads", "ignites", "smolders", "roars",
        ],
    },
    "smoke": {
        "object": ["Smoke", "Cigarette smoke", "Industrial smoke", "Campfire smoke"],
        "verb": [
            "billows", "drifts", "hovers", "rises",
            "smolders", "lingers", "wafts", "emerges",
        ],
    },
    "smoking": {
        "subject": [
            "A person", "A man", "A woman", "An individual",
        ],
        "action": [
            "is smoking a cigarette",
            "is holding a lit cigarette",
            "is lighting a cigarette",
            "is exhaling smoke",
        ],
    },
}

# =============================================================================
# Hard negative info  --  per-class pools that visually resemble the event
# class but are actually normal. Reuses the parent class's template/fields,
# and is labeled as class 0 (normal).
# =============================================================================
HARD_NEGATIVE_INFO: Dict[str, Dict[str, List[str]]] = {
    "falldown": {
        "subject": [
            "A worker", "A child", "A man", "A woman",
            "An elderly person", "Someone", "A pedestrian",
            "Only the upper body",
            "Only the lower body",
            "A partial body",
            "Partially out of frame",
        ],
        "action": [
            "is sitting on a chair",
            "is squatting",
            "is bending forward",
        ],
    },
    "fire": {
        "object": [
            "A red light", "A neon sign", "An orange lamp",
            "A sunset reflection", "A heat lamp", "A spotlight",
            "A warm-colored light", "A red lantern",
        ],
        "verb": [
            "shines", "glows", "flickers", "illuminates",
            "reflects", "gleams", "twinkles",
        ],
    },
    "smoke": {
        "object": [
            "Fog", "Mist",
            "A dust cloud", "A cloud of dust",
            "A white plastic bag", "A white sheet",
        ],
        "verb": [
            "drifts", "rises", "floats", "lingers",
            "swirls", "dissipates", "wafts",
        ],
    },
}

# =============================================================================
# Per-class sentence templates  --  arrange keywords in natural English order
# =============================================================================
#  Format-string keys must match the dict keys defined above.
TEMPLATES: Dict[str, str] = {
    # who is doing what, where in the frame, in what place
    "normal":   "{subject} {action} {position} in the {place}.",
    "falldown": "{subject} {action} {position} in the {place}.",
    # object + verb, where in the frame, environment
    "fire":     "{object} {verb} {position} {environment}.",
    "smoke":    "{object} {verb} {position} {environment}.",
    # who is doing what, where in the frame, in what place
    "smoking":  "{subject} {action} {position} in the {place}.",
}

# =============================================================================
# Per-class field assignment  --  which keys come from EVENT_INFO vs SCENE_INFO
# =============================================================================
FIELDS: Dict[str, Dict[str, str]] = {
    "normal":   {"subject": "event", "action": "event",
                 "position": "scene", "place": "scene"},
    "falldown": {"subject": "event", "action": "event",
                 "position": "scene", "place": "scene"},
    "fire":     {"object": "event", "verb": "event",
                 "position": "scene", "environment": "scene"},
    "smoke":    {"object": "event", "verb": "event",
                 "position": "scene", "environment": "scene"},
    "smoking":  {"subject": "event", "action": "event",
                 "position": "scene", "place": "scene"},
}


def _pool(cls: str, key: str, source: str) -> List[str]:
    if source == "event":
        return EVENT_INFO[cls][key]
    if source == "scene":
        return SCENE_INFO[key]
    raise ValueError(f"unknown source '{source}' for {cls}.{key}")


def generate_for_class(cls: str) -> List[Tuple[int, str]]:
    """Cartesian product over every keyword pool used by the class template."""
    template = TEMPLATES[cls]
    fields = FIELDS[cls]
    keys = list(fields.keys())
    pools: List[Iterable[str]] = [_pool(cls, k, fields[k]) for k in keys]

    label = CLASS_MAP[cls]
    rows: List[Tuple[int, str]] = []
    for combo in itertools.product(*pools):
        kwargs = dict(zip(keys, combo))
        rows.append((label, template.format(**kwargs)))
    return rows


def generate_hard_negatives_for_class(cls: str) -> List[Tuple[int, str]]:
    """Hard negatives reuse the class template/fields but draw event pools
    from HARD_NEGATIVE_INFO and are labeled as the 'normal' class."""
    if cls not in HARD_NEGATIVE_INFO:
        return []
    template = TEMPLATES[cls]
    fields = FIELDS[cls]
    keys = list(fields.keys())
    pools: List[Iterable[str]] = []
    for k in keys:
        source = fields[k]
        if source == "event":
            pools.append(HARD_NEGATIVE_INFO[cls][k])
        elif source == "scene":
            pools.append(SCENE_INFO[k])
        else:
            raise ValueError(f"unknown source '{source}' for {cls}.{k}")

    label = CLASS_MAP["normal"]
    rows: List[Tuple[int, str]] = []
    for combo in itertools.product(*pools):
        kwargs = dict(zip(keys, combo))
        rows.append((label, template.format(**kwargs)))
    return rows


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
