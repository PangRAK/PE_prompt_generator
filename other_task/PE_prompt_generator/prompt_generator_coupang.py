#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Per-category prompt generator with Perception-LM-3B (+ hard negatives)
- For each selected (base/HN) category, generate up to 5 dataset-style captions per image.
- Base: normal, falldown, fire, smoke, smoking
- Hard Negative (HN): falldown_hn, fire_hn, smoke_hn, smoking_hn
- Category-wise generation (separate calls) for stability
- Optional: style few-shot examples from a CSV (class in CSV: 0..4 only)

Output:
  - Saves ONE JSON per image under --out_dir, named as <image_stem>.json
  - If name collision occurs, appends a short hash: <image_stem>_<hash8>.json

Examples:
  # fire+smoke만 (+ 기본으로 fire_hn, smoke_hn 자동 포함)
  python plm3b_prompts_catwise.py --input /path/frames --out_dir /path/jsons --classes 2 3

  # fire만, HN 자동 제외
  python plm3b_prompts_catwise.py --input /path/frames --out_dir /path/jsons --classes 2 --no-include_hn

  # smoking_hn만 직접 생성
  python plm3b_prompts_catwise.py --input /path/frames --out_dir /path/jsons --classes 8

  # 0~4 전부 + fire_hn만 추가로 명시
  python plm3b_prompts_catwise.py --input /path/frames --out_dir /path/jsons --classes 0,1,2,3,4,6
"""

import os
import re
import csv
import json
import argparse
import hashlib
import unicodedata

from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from PIL import Image
from transformers import (
    PerceptionLMForConditionalGeneration,
    PerceptionLMProcessor,
    set_seed,
)

# ----- Categories & mapping -----
BASE_CATEGORIES = ["normal", "smoke", "fire", "smoking", "falldown"]
HN_MAP = {"smoke": "smoke_hn", "fire": "fire_hn", "smoking": "smoking_hn", "falldown": "falldown_hn"}
HN_REVERSE = {v: k for k, v in HN_MAP.items()}
HN_CATEGORIES = list(HN_MAP.values())
ALL_CATEGORIES = BASE_CATEGORIES + HN_CATEGORIES

# CLI 숫자 -> 카테고리 매핑 (0..8)
CLASS_TO_CAT = {
    "0": "normal",
    "1": "falldown",
    "2": "fire",
    "3": "smoke",
    "4": "smoking",
    "5": "falldown_hn",
    "6": "fire_hn",
    "7": "smoke_hn",
    "8": "smoking_hn",
}

SYSTEM_PROMPT = (
    "You are an image-conditioned CAPTION WRITER."
    "Given an image and a target category, write dataset-style, single-sentence captions. "
    "Never ask questions or give commands. Avoid negations like 'no/not/without/none/absent'."
    "Write it as declarative sentences without special characters."
)

# ----- IO helpers -----
def find_images(paths: List[str]) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    found = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for ext in exts:
                found.extend(sorted(p.rglob(f"*{ext}")))
        elif p.is_file() and p.suffix.lower() in exts:
            found.append(p)
    return sorted(set(found))

def load_style_examples(csv_path: Optional[str], per_cat: int) -> Dict[str, List[str]]:
    """CSV에서 스타일 예시 로드 (0=normal,1=falldown,2=fire,3=smoke,4=smoking).
       HN 카테고리는 예시 사용 안 함(빈 리스트 유지)."""
    style: Dict[str, List[str]] = {c: [] for c in ALL_CATEGORIES}
    if not csv_path:
        return style
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            buckets: Dict[str, List[str]] = {c: [] for c in BASE_CATEGORIES}
            for row in reader:
                cls = str(row.get("class", "")).strip()
                prompt = str(row.get("prompt", "")).strip()
                cat = CLASS_TO_CAT.get(cls)
                if cat in BASE_CATEGORIES and prompt:
                    if 5 <= len(prompt.split()) <= 20 and not prompt.endswith("?"):
                        buckets[cat].append(prompt)
            for cat in BASE_CATEGORIES:
                style[cat] = buckets[cat][:per_cat]
    except Exception:
        pass
    return style

def make_bad_words_ids(tokenizer, words: List[str]):
    ids = []
    for w in words:
        toks = tokenizer(w, add_special_tokens=False).input_ids
        if toks:
            ids.append(toks)
    return ids if ids else None

# ----- Prompt builders -----
def build_cat_instruction(cat: str, style_examples: List[str]) -> str:
    """일반 카테고리 프롬프트(positive/normal)."""
    if cat == "normal":
        lines = [
            "You are given exactly one image. Target category: `normal`.",
            "Write IMAGE-WIDE English CAPTIONS (single sentences) that summarize the entire scene.",
            "Generate 5 captions each for an image at coarse, medium, and fine levels, and return them ONLY as a JSON array of 15(5 each coarse, medium, and fine) strings."
        ]
    else:
        lines = [
            f"You are given exactly one image. Target category: `{cat}`.",
            "Write IMAGE-SPECIFIC English CAPTIONS (single sentences), assuming this event is happening in THIS scene.",
            "Ground each caption in visible details: objects, colors, clothing, posture, environment, spatial cues, time-of-day.",
            "Write EXACTLY 5 concise DECLARATIVE sentences (6–30 words).",
            "STRICTLY FORBIDDEN: questions, commands, negations, placeholders, repeated wording.",
            'Return ONLY a JSON array of 5 strings, like: ["...", "...", "...", "...", "..."].',
        ]
    if style_examples:
        lines.append("STYLE EXAMPLES (tone/structure only):")
        for ex in style_examples:
            s = ex.strip()
            lines.append(f"- {s[:160]}")
    return "\n".join(lines)

def build_hn_instruction(base_cat: str) -> str:
    """하드 네거티브 전용 프롬프트."""
    exemplars = {
        "falldown": [
            "kneeling to tie a shoe on the floor",
            "sitting and resting on the ground",
            "bending to pick up an item",
            "crouching to look under a shelf",
        ],
        "fire": [
            "orange sunset reflections on surfaces",
            "warm-colored lights or signage glowing",
            "heater or lamp casting an orange glow",
            "polished metal reflecting red objects",
        ],
        "smoke": [
            "fog, steam, or breath in cold air",
            "dust, mist, or lens haze",
            "sunbeams through glass creating a hazy look",
            "spray or humidifier vapor indoors",
        ],
        "smoking": [
            "holding a pen or straw near the mouth",
            "chewing gum or licking a lollipop",
            "talking while exhaling in cold weather",
            "drinking from a bottle with one hand near face",
        ],
    }
    forbidden_hint = {
        "falldown": "Avoid words like: fall, fallen, falling, collapsed, prone.",
        "fire": "Avoid words like: fire, flame, flames, blaze, burning.",
        "smoke": "Avoid words like: smoke, smoky, smog, haze.",
        "smoking": "Avoid words like: smoking, cigarette, cigar, vape.",
    }[base_cat]
    idea = ", ".join(exemplars[base_cat])

    lines = [
        f"You are given exactly one image. Target category: `{base_cat}_hn` (hard negative).",
        f"Write IMAGE-SPECIFIC English CAPTIONS describing benign situations that could be confused with `{base_cat}`.",
        "Each sentence should present a plausible look-alike scenario grounded in THIS frame, without stating that the event is absent.",
        "Do NOT use explicit negations and do NOT claim the event is absent.",
        forbidden_hint,
        "Favor concrete visual details: objects, colors, posture/motion, environment, and broad spatial cues.",
        f"Examples of confusable concepts: {idea}. Use them only if they match the scene.",
        "Write EXACTLY 5 concise DECLARATIVE sentences (6–30 words), varied in wording.",
        "STRICTLY FORBIDDEN: questions, commands, bullet-like lists, speculation, repeated phrasing.",
        'Return ONLY a JSON array of 5 strings, like: ["...", "...", "...", "...", "..."].',
    ]
    return "\n".join(lines)

# ----- Parsing & filtering -----
def _json_loads_maybe(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None

def _extract_bracket_block(t: str) -> Optional[str]:
    lb, rb = t.find("["), t.rfind("]")
    if lb != -1 and rb != -1 and rb > lb:
        return t[lb:rb+1]
    return None

def _extract_quoted_strings_loose(t: str) -> List[str]:
    items = []
    for m in re.finditer(r'(["\'])(.{3,}?)\1', t, flags=re.DOTALL):
        s = m.group(2).strip()
        s = re.sub(r"\s+", " ", s)
        items.append(s)
    return items

def robust_list_extract(text: str) -> Optional[List[str]]:
    t = text.strip()

    obj = _json_loads_maybe(t)
    if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
        return obj

    block = _extract_bracket_block(t)
    if block:
        obj = _json_loads_maybe(block)
        if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
            return obj

    cand = block if block else t
    cand2 = re.sub(r",\s*\]", "]", cand)
    if "'" in cand2 and '"' not in cand2:
        cand2 = re.sub(r"\s*'\s*", '"', cand2)
    obj = _json_loads_maybe(cand2)
    if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
        return obj

    obj = _json_loads_maybe(t)
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                return v

    loose = _extract_quoted_strings_loose(t)
    if loose:
        return loose

    return None

def _is_bad_sentence(cat: str, s: str) -> bool:
    s_stripped = s.strip()
    if not s_stripped:
        return True
    if s_stripped.endswith("?"):
        return True
    wc = len(s_stripped.split())
    if wc < 6 or wc > 50:
        return True
    return False

def clean_and_limit(cat: str, items: List[str]) -> List[str]:
    _SPECIALS_RE = re.compile(
    r"[^0-9A-Za-z\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F\s\.\,]+"
)
    out, seen = [], set()
    if not items:
        return out
    for s in items:
        if isinstance(s, str):
            # s2 = re.sub(r"\s+", " ", s.strip())
            s2 = unicodedata.normalize("NFKC", s)
            s2 = re.sub(r"\s+", " ", s2.strip())
            s2 = _SPECIALS_RE.sub("", s2)
            s2 = re.sub(r"\s+", " ", s2).strip()
            if s2 and not _is_bad_sentence(cat, s2):
                key = s2.lower()
                if key not in seen:
                    out.append(s2)
                    seen.add(key)
        if len(out) >= 15:
            break
    return out

# ----- Utils -----
def to_device(batch):
    for k, v in list(batch.items()):
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return batch

def parse_selected_categories(raw_tokens: List[str]) -> List[str]:
    """--classes 인자에서 선택된 카테고리 목록(기본+HN)을 순서 유지하며 추출."""
    seen = set()
    selected: List[str] = []
    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.extend([t for t in tok.split(",") if t.strip() != ""])
    for t in tokens:
        key = t.strip()
        cat = CLASS_TO_CAT.get(key)
        if cat and cat not in seen:
            selected.append(cat)
            seen.add(cat)
    return selected

def decide_out_dir(args_out_dir: Optional[str], legacy_output: Optional[str]) -> Path:
    """
    --out_dir가 있으면 그걸 사용.
    --out_dir가 없고 --output만 있으면:
      - output이 디렉토리면 그대로 사용
      - output이 파일 경로면 그 부모 디렉토리를 사용
    둘 다 없으면 현재 디렉토리의 'prompts_plm3b' 사용.
    """
    if args_out_dir:
        return Path(args_out_dir)
    if legacy_output:
        p = Path(legacy_output)
        if p.suffix.lower() == ".json":
            return p.parent if p.parent != Path("") else Path("./prompts_plm3b")
        # 디렉토리로 보이면 그대로
        return p
    return Path("./prompts_plm3b")

def make_unique_json_path(out_dir: Path, img_path: Path, used_names: set) -> Path:
    """
    이미지 파일명(stem).json으로 저장하되, 충돌 시 짧은 해시를 덧붙여 유니크 보장.
    """
    stem = Path(img_path).stem
    candidate = out_dir / f"{stem}.json"
    if candidate.name not in used_names and not candidate.exists():
        used_names.add(candidate.name)
        return candidate
    # 충돌 처리
    h = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()[:8]
    candidate = out_dir / f"{stem}_{h}.json"
    used_names.add(candidate.name)
    return candidate

# ----- Main -----
def main():
    parser = argparse.ArgumentParser(description="Category-wise prompt generation with PLM-3B (+ hard negatives)")
    parser.add_argument("--input", nargs="+", required=True, help="Image files or directories.")
    # 신규: 저장 폴더
    parser.add_argument("--out_dir", type=str, default=None, help="Directory to save per-image JSON files.")
    # 하위 호환: 예전 --output 인자도 받아서 디렉토리로 해석
    parser.add_argument("--output", type=str, default=None, help="[Deprecated] If directory, used as --out_dir. If a JSON path, parent dir is used.")
    # 선택 카테고리: 0..8
    parser.add_argument(
        "--classes", nargs="+", type=str, default=["0","1","2","3","4"],
        help=("Target classes (space/comma-separated). "
              "0=normal,1=falldown,2=fire,3=smoke,4=smoking,5=falldown_hn,6=fire_hn,7=smoke_hn,8=smoking_hn")
    )
    # HN 자동 포함/제외 (명시한 5~8은 항상 존중)
    try:
        from argparse import BooleanOptionalAction
        parser.add_argument("--include_hn", action=BooleanOptionalAction, default=True,
                            help="Auto-add HN for selected base categories (ignored if the HN is explicitly listed).")
    except Exception:
        parser.add_argument("--include_hn", action="store_true", default=True,
                            help="Auto-add HN for selected base categories (ignored if the HN is explicitly listed).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=-1,
        help="Random seed. Use -1 to randomize on each run.")    
    parser.add_argument("--max_num_tiles", type=int, default=36)
    parser.add_argument("--tile_size", type=int, default=448)
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN"))
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto","bf16","fp16","fp32"])
    parser.add_argument("--repetition_penalty", type=float, default=1.18)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=4)
    parser.add_argument("--style_csv", type=str, default=None)
    parser.add_argument("--style_per_cat", type=int, default=0)
    parser.add_argument("--cat_retries", type=int, default=1, help="per-category retry times on parse failure")
    args = parser.parse_args()

    if args.seed is None or args.seed < 0:
        effective_seed = int.from_bytes(os.urandom(4), "big")
    else:
        effective_seed = args.seed
    set_seed(effective_seed)
    
    image_paths = find_images(args.input)
    if not image_paths:
        raise SystemExit("No images found.")

    # 출력 폴더 결정 & 생성
    out_dir = decide_out_dir(args.out_dir, args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {out_dir.resolve()}")

    # 선택 카테고리 파싱
    selected_all = parse_selected_categories(args.classes)
    if not selected_all:
        raise SystemExit("No valid classes parsed. Use --classes with 0..8.")

    # 분리: 기본/명시 HN
    base_cats_to_run = [c for c in selected_all if c in BASE_CATEGORIES]
    hn_cats_explicit = [c for c in selected_all if c in HN_CATEGORIES]

    # 자동 HN 추가 (이미 명시된 것은 제외)
    if args.include_hn:
        auto_hn = [HN_MAP[c] for c in base_cats_to_run if c in HN_MAP and HN_MAP[c] not in hn_cats_explicit]
    else:
        auto_hn = []
    hn_cats_to_run = hn_cats_explicit + auto_hn

    # dtype
    if args.dtype == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    elif args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model_id = "facebook/Perception-LM-3B"
    model = PerceptionLMForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map="auto", token=args.hf_token
    )
    processor = PerceptionLMProcessor.from_pretrained(model_id, token=args.hf_token)

    # tiling default
    try:
        if hasattr(processor, "image_processor"):
            ip = processor.image_processor
            if hasattr(ip, "vision_input_type"): ip.vision_input_type = "thumb+tile"
            if hasattr(ip, "tile_size"): ip.tile_size = args.tile_size
            if hasattr(ip, "max_num_tiles"): ip.max_num_tiles = args.max_num_tiles
    except Exception:
        pass

    # 금지 토큰
    base_bad_words_ids = make_bad_words_ids(processor.tokenizer, ["?"])
    HN_FORBIDDEN_WORDS = {
        "falldown": ["fall", "fallen", "falling", "collapsed", "prone"],
        "fire": ["fire", "flame", "flames", "blaze", "burning"],
        "smoke": ["smoke", "smoky", "smog", "haze"],
        "smoking": ["smoking", "cigarette", "cigar", "vape"],
    }

    style_bank = load_style_examples(args.style_csv, args.style_per_cat)

    total = len(image_paths)
    used_names = set()  # out_dir 내 파일명 충돌 방지

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{total}] Processing image: {img_path}", flush=True)

        rec: Dict[str, Any] = {
            "image_id": str(img_path),
            "prompts": {k: [] for k in ALL_CATEGORIES},
            "meta": {
                "model": model_id,
                "tiling": f"thumb+tile, tile_size={args.tile_size}, max_num_tiles={args.max_num_tiles}",
                "seed": effective_seed,
                "selected_categories": base_cats_to_run + hn_cats_to_run,
            },
        }

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            rec["error"] = f"Image load error: {e}"
            # 그래도 이미지별 JSON으로 저장
            json_path = make_unique_json_path(out_dir, Path(img_path), used_names)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=2)
            print(f"  -> Saved with error: {json_path.name}")
            continue

        # 1) 기본 카테고리
        for cat in base_cats_to_run:
            style_examples = style_bank.get(cat, [])
            user_text = build_cat_instruction(cat, style_examples)

            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text",  "text": user_text},
                ]},
            ]
            prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(images=[img], text=[prompt_str], return_tensors="pt")
            if hasattr(inputs, "to"):
                inputs = inputs.to(model.device)
            else:
                inputs = to_device(inputs)

            parsed: Optional[List[str]] = None
            raw_text: Optional[str] = None

            tries = 0
            while tries <= args.cat_retries and parsed is None:
                tries += 1
                with torch.inference_mode():
                    
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        do_sample=True,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        bad_words_ids=base_bad_words_ids,
                        pad_token_id=processor.tokenizer.eos_token_id,
                    )
                input_len = inputs["input_ids"].shape[1]
                gen_only = output_ids[:, input_len:]
                raw_text = processor.tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0].strip()
                parsed = robust_list_extract(raw_text)

                if parsed is None and tries <= args.cat_retries:
                    retry_messages = [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": user_text + "\n\nIMPORTANT: Return ONLY a JSON array of 5 strings (no keys, no prose)."},
                        ]},
                    ]
                    retry_prompt = processor.apply_chat_template(retry_messages, add_generation_prompt=True, tokenize=False)
                    inputs = processor(images=[img], text=[retry_prompt], return_tensors="pt")
                    if hasattr(inputs, "to"):
                        inputs = inputs.to(model.device)
                    else:
                        inputs = to_device(inputs)

            if parsed is None:
                rec.setdefault("errors_by_cat", {})[cat] = {
                    "error": "parse-failed",
                    "raw": (raw_text or "")[:500],
                }
            else:
                cleaned = clean_and_limit(cat, parsed)
                rec["prompts"][cat] = cleaned
                if len(cleaned) < 5:
                    rec.setdefault("errors_by_cat", {})[cat] = {
                        "error": "insufficient-items",
                        "got": len(cleaned),
                        "raw": (raw_text or "")[:500],
                    }

        # 2) HN 카테고리
        for hn_cat in hn_cats_to_run:
            base = HN_REVERSE[hn_cat]
            user_text = build_hn_instruction(base)

            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text",  "text": user_text},
                ]},
            ]
            prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(images=[img], text=[prompt_str], return_tensors="pt")
            if hasattr(inputs, "to"):
                inputs = inputs.to(model.device)
            else:
                inputs = to_device(inputs)

            hn_bad_words = ["?"] + HN_FORBIDDEN_WORDS.get(base, [])
            hn_bad_words_ids = make_bad_words_ids(processor.tokenizer, hn_bad_words)

            parsed: Optional[List[str]] = None
            raw_text: Optional[str] = None

            tries = 0
            while tries <= args.cat_retries and parsed is None:
                tries += 1
                with torch.inference_mode():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        do_sample=True,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        bad_words_ids=hn_bad_words_ids,
                        pad_token_id=processor.tokenizer.eos_token_id,
                    )
                input_len = inputs["input_ids"].shape[1]
                gen_only = output_ids[:, input_len:]
                raw_text = processor.tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0].strip()
                parsed = robust_list_extract(raw_text)

                if parsed is None and tries <= args.cat_retries:
                    retry_messages = [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": user_text + "\n\nIMPORTANT: Return ONLY a JSON array of 5 strings (no keys, no prose)."},
                        ]},
                    ]
                    retry_prompt = processor.apply_chat_template(retry_messages, add_generation_prompt=True, tokenize=False)
                    inputs = processor(images=[img], text=[retry_prompt], return_tensors="pt")
                    if hasattr(inputs, "to"):
                        inputs = inputs.to(model.device)
                    else:
                        inputs = to_device(inputs)

            if parsed is None:
                rec.setdefault("errors_by_cat", {})[hn_cat] = {
                    "error": "parse-failed",
                    "raw": (raw_text or "")[:500],
                }
            else:
                cleaned = clean_and_limit(hn_cat, parsed)
                rec["prompts"][hn_cat] = cleaned
                if len(cleaned) < 5:
                    rec.setdefault("errors_by_cat", {})[hn_cat] = {
                        "error": "insufficient-items",
                        "got": len(cleaned),
                        "raw": (raw_text or "")[:500],
                    }

        # ---- 이미지별 JSON으로 저장 ----
        json_path = make_unique_json_path(out_dir, Path(img_path), used_names)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        print(f"  -> Saved: {json_path.name}", flush=True)

    print(f"[OK] Saved {total} JSON files to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
