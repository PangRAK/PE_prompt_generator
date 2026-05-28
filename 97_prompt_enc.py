#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any


def replace_prompt_with_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (None if key == "prompt" else replace_prompt_with_none(child))
            for key, child in value.items()
        }

    if isinstance(value, list):
        return [replace_prompt_with_none(item) for item in value]

    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace every 'prompt' field in a JSON file with null."
    )
    parser.add_argument("input_json", type=Path, help="Input JSON file path")
    parser.add_argument(
        "-o",
        "--output-json",
        type=Path,
        help="Output JSON file path. Defaults to '<input_stem>_prompt_none.json'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input_json
    output_path = args.output_json or input_path.with_name(
        f"{input_path.stem}_prompt_none{input_path.suffix}"
    )

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    converted = replace_prompt_with_none(data)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=4)
        f.write("\n")

    print(f"Saved output to: {output_path}")


if __name__ == "__main__":
    main()
