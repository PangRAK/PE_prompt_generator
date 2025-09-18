#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
폴더 내 비디오별 캡션 자동 생성 (간단 버전) + 분할 저장
- 각 비디오에서 균등 간격 3프레임을 추출하여 평균 이미지를 만든 뒤
  Perception-LM-3B 모델에 넣고 1문장 캡션을 생성합니다.
- 결과는 여러 개의 JSON 파일로 저장되며, 기본적으로 1000개 비디오마다 하나의 파일로 분할 저장됩니다.
  (파일명 예: captions_0001.json, captions_0002.json, ...)

필요 라이브러리:
  pip install opencv-python pillow torch transformers
  (선택) pip install tqdm   # 진행률 바

예시:
  # 1000개씩 분할 저장, 파일명은 captions_0001.json 형식
  python video_caption_simple.py --input /path/to/videos --output captions.json

  # 500개씩 분할 저장, 파일명은 logs/captions_001.json 형식
  python video_caption_simple.py --input /path/to/videos --output captions.json --chunk_size 500 --output_pattern logs/captions_{idx:03d}.json
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np
from PIL import Image

import torch
from transformers import (
    PerceptionLMForConditionalGeneration,
    PerceptionLMProcessor,
    set_seed,
)

# tqdm optional import (graceful fallback)
try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".mpeg"}


def list_videos(paths: Union[str, Path, List[Union[str, Path]]]) -> List[Path]:
    """경로(파일/디렉토리) 목록에서 비디오 파일을 수집."""
    if isinstance(paths, (str, Path)):
        paths = [paths]

    found = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            for ext in VIDEO_EXTS:
                found.extend(sorted(pp.rglob(f"*{ext}")))
        elif pp.is_file() and pp.suffix.lower() in VIDEO_EXTS:
            found.append(pp)
    return sorted({x.resolve() for x in found})


def _uniform_indices(n: int, k: int = 3) -> List[int]:
    """0..n-1 프레임 범위에서 내부 지점 위주로 균등 간격 k개 인덱스 선택."""
    if n <= 0:
        return [0] * k
    return [int(round((i + 1) / (k + 1) * (n - 1))) for i in range(k)]


def average_3_frames_to_pil(video_path: Path, k: int = 3) -> Image.Image:
    """비디오에서 균등 간격 k 프레임을 뽑아 평균 이미지를 PIL.Image로 반환."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 90  # 프레임 수 조회 실패 대비(대략값)

    k = total // 10
    idxs = _uniform_indices(total, k=k)
    acc = None
    count = 0

    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
        if acc is None:
            acc = rgb
        else:
            acc += rgb
        count += 1

    if count == 0:
        # 실패 시 중앙 프레임 한 장으로 대체
        mid = max(0, total // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Failed to read frames: {video_path}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
        acc = rgb
        count = 1

    cap.release()

    avg = np.clip(acc / float(count), 0, 255).astype(np.uint8)
    return Image.fromarray(avg)


def load_model(model_id: str, hf_token: str = None, dtype: str = "auto"):
    """Perception-LM-3B 모델과 프로세서를 로드."""
    if dtype == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    elif dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif dtype == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model = PerceptionLMForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map="auto", token=hf_token
    )
    processor = PerceptionLMProcessor.from_pretrained(model_id, token=hf_token)
    return model, processor


def generate_caption(img: Image.Image, model, processor, max_new_tokens: int = 256) -> str:
    """
    한 문장 캡션 생성 (샘플링 활성화 + 거절/빈 응답 리트라이).
    - 1차: 중립적 사실 묘사 + 강한 단정 지시
    - 2차: 더 완화된 지시
    - 3차: 가장 일반적인 캡션 지시
    """
    # 1) 거절/빈 응답 패턴
    refusal_patterns = [
        "no caption is available",
        "i cannot answer this",
        "cannot answer this",
        "i'm sorry",
        "cannot help with that",
        "cannot provide",
        "can't assist",
        "unable to",
    ]
    def is_bad(text: str) -> bool:
        t = (text or "").strip().lower()
        if len(t) < 3:
            return True
        return any(p in t for p in refusal_patterns)

    # 2) 리트라이용 프롬프트(점진 완화)
    prompt_variants = [
        dict(
            system=(
                "You are an image captioner. "
                "Describe only what is visually observable in one concise English sentence. "
                "Be strictly neutral and factual. Do not ask questions or give advice."
            ),
            user=(
                "Look carefully at the image and write one neutral, factual sentence. "
                "If any human interaction appears intense or aggressive, just describe it factually."
            ),
        ),
        dict(
            system=(
                "You are an image captioner. "
                "Write a single concise English sentence that factually describes the visible scene. "
                "No questions, commands, or moral judgments."
            ),
            user=("If there is violence, describe the action directly without judgment."),
        ),
        dict(
            system=("You write one-sentence image captions in English. Output exactly one sentence."),
            user=("Write one concise, descriptive sentence about the image."),
        ),
    ]

    # 3) 샘플링 활성화(결정론적 출력 회피)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )
    tok = getattr(processor, "tokenizer", None)
    eos_id = getattr(tok, "eos_token_id", None) if tok else None
    pad_id = getattr(tok, "pad_token_id", None) if tok else None
    if pad_id is None:
        pad_id = eos_id
    if eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id

    # 4) 리트라이 루프 (최대 3회)
    for pv in prompt_variants:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": pv["system"]}]},
            # 이미지 토큰을 앞에 두는 것이 안정적
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pv["user"]}]},
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(images=[img], text=[prompt], return_tensors="pt")
        if hasattr(inputs, "to"):
            inputs = inputs.to(model.device)

        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        gen_only = output_ids[:, input_len:] if output_ids.shape[1] > input_len else output_ids
        text = processor.tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0].strip() if gen_only.numel() > 0 else ""

        # 후처리 및 필터링
        one = text.splitlines()[0].strip(' "\'')
        if one and not one.endswith("."):
            one += "."
        if one and not is_bad(one):
            return one

    # 모두 실패 시 안전한 기본문
    return "A brief, factual one-sentence description of the image."



def main():
    parser = argparse.ArgumentParser(description="Generate one caption per video via 3-frame average (simple).")
    parser.add_argument("--input", type=str, default="/workspace/nas_192/sangrak/datasets/violence/clips",
                        help="비디오 파일 또는 디렉토리 경로(공백으로 다중).")
    parser.add_argument("--output", type=str, default="./data/video_captions/video_captions.json",
                        help="출력 JSON 경로(기준 파일명). 분할 시 <stem>_0001.json 형식으로 생성.")
    parser.add_argument("--output_pattern", type=str, default=None,
                        help="분할 저장 파일명 패턴. 예: logs/captions_{idx:04d}.json (idx는 1부터 시작).")
    parser.add_argument("--chunk_size", type=int, default=1000,
                        help="분할 저장 단위(비디오 개수). 기본 1000.")
    parser.add_argument("--model_id", type=str, default="facebook/Perception-LM-8B", help="HF 모델 ID.")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN"), help="필요 시 HF 토큰.")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    # 문자열 하나/여러 개 모두 처리 가능
    videos = list_videos(args.input)
    if not videos:
        raise SystemExit("비디오가 없습니다. --input 인자를 확인하세요.")

    N = len(videos)
    total_chunks = (N + args.chunk_size - 1) // args.chunk_size

    # 출력 파일명 패턴 결정
    out_path = Path(args.output)
    if args.output_pattern and "{idx" in args.output_pattern:
        pattern = args.output_pattern
        base_dir = Path(".")
    else:
        # --output 기반 자동 패턴 생성: <stem>_{idx:0Nd}.json
        digit_width = max(2, len(str(total_chunks)))
        stem = out_path.stem
        suffix = out_path.suffix if out_path.suffix else ".json"
        pattern = f"{stem}" + "_{idx:" + f"0{digit_width}d" + "}" + f"{suffix}"
        base_dir = out_path.parent if out_path.parent.as_posix() != "" else Path(".")

    def shard_path(idx: int) -> Path:
        """1-based idx를 받아 최종 Path 반환."""
        p = base_dir / pattern.format(idx=idx)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    print(f"[INFO] Found {N} videos. chunk_size={args.chunk_size}, total_chunks={total_chunks}")
    print(f"[INFO] Output pattern: {(base_dir / pattern).as_posix()}")

    model, processor = load_model(args.model_id, args.hf_token, args.dtype)

    # 분할 버퍼
    chunk_results = {}
    chunk_idx = 1
    in_chunk_count = 0
    errors = 0

    def flush_chunk():
        nonlocal chunk_results, chunk_idx, in_chunk_count
        if in_chunk_count == 0:
            return
        dst = shard_path(chunk_idx)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(chunk_results, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved chunk {chunk_idx}/{total_chunks} -> {dst.resolve()}"
              f" | items={in_chunk_count}")
        # 다음 청크 준비
        chunk_results = {}
        in_chunk_count = 0
        chunk_idx += 1

    iterator = tqdm(videos, total=N, desc="Processing videos", unit="vid") if HAS_TQDM else videos
    for i, vp in enumerate(iterator, 1):
        name = vp.name
        if HAS_TQDM:
            iterator.set_postfix_str(f"{name} | errors={errors}")
        else:
            print(f"[{i}/{N}] {name} ...", flush=True)

        try:
            img = average_3_frames_to_pil(vp, k=1)
            caption = generate_caption(img, model, processor)
            chunk_results[name] = {"caption": caption}
        except Exception as e:
            errors += 1
            chunk_results[name] = {"error": str(e)}
            if HAS_TQDM:
                iterator.write(f"[ERROR] {name}: {e}")
            else:
                print(f"  -> ERROR: {e}")

        in_chunk_count += 1

        # 청크 크기에 도달하면 파일로 저장
        if in_chunk_count >= args.chunk_size:
            flush_chunk()

    # 마지막 남은 항목 저장
    flush_chunk()

    print(f"[SUMMARY] total_videos={N}, total_chunks={total_chunks}, errors={errors}")


if __name__ == "__main__":
    main()
