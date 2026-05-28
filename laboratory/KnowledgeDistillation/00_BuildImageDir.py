#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build an image directory for KD training by sampling frames from videos.

Pipeline
--------
Given an input folder:
    * find every .mp4 in the folder (recursive),
    * locate the matching label CSV next to each video (same stem,
      e.g. foo.mp4 <-> foo.csv),
    * read the per-frame labels and split the video into contiguous
      segments where each segment is either "event" or "normal",
    * within each segment, sample k frames at equal intervals,
    * decode those frames with OpenCV and write them to --output-dir.

Label CSV schema
----------------
Header must contain a 'frame' column. The remaining columns are
treated as label columns. A frame is "event" iff any non-'normal'
label column has a non-zero value. Supports both:
    frame,falldown
    frame,normal,falldown,fire,smoke,smoking

Output filename
---------------
<video_stem>__seg<seg_idx>_<event|normal>__f<frame_idx>.jpg
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import decord
import numpy as np
from tqdm import tqdm

decord.bridge.set_bridge("native")


VIDEO_EXTS = (".mp4",)


# =============================================================================
# Label CSV loading
# =============================================================================
def read_frame_event_map(csv_path: Path) -> Dict[int, int]:
    """Return {frame_idx: 0/1} where 1 means 'event' (any non-normal label
    column is non-zero)."""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"no header in {csv_path}")
        fieldnames = [n.strip() for n in reader.fieldnames]
        if "frame" not in fieldnames:
            raise ValueError(
                f"'frame' column missing in {csv_path}, columns={fieldnames}"
            )
        # 'event' columns = everything except 'frame' and 'normal'
        event_cols = [n for n in fieldnames if n not in ("frame", "normal")]

        out: Dict[int, int] = {}
        for row in reader:
            frame_raw = (row.get("frame") or "").strip()
            if frame_raw == "":
                continue
            frame_idx = int(frame_raw)

            is_event = 0
            if event_cols:
                for col in event_cols:
                    raw = (row.get(col) or "").strip()
                    if raw == "":
                        continue
                    try:
                        v = int(float(raw))
                    except ValueError:
                        continue
                    if v != 0:
                        is_event = 1
                        break
            else:
                # Only a 'normal' label column was supplied -> event = !normal
                raw = (row.get("normal") or "").strip()
                try:
                    is_event = 0 if int(float(raw)) != 0 else 1
                except ValueError:
                    is_event = 0
            out[frame_idx] = is_event
    return out


# =============================================================================
# Segmentation + sampling
# =============================================================================
def split_into_segments(
    frame_event_map: Dict[int, int],
    total_frames: int,
) -> List[Tuple[int, int, int]]:
    """Walk frames [0, total_frames) in order and produce contiguous
    segments. Each segment is (start_frame, end_frame_inclusive, label).
    Frames missing from the CSV inherit the previous frame's label
    (or 0 if at the start)."""
    segments: List[Tuple[int, int, int]] = []
    if total_frames <= 0:
        return segments

    last_label = frame_event_map.get(0, 0)
    seg_start = 0
    for i in range(1, total_frames):
        cur = frame_event_map.get(i, last_label)
        if cur != last_label:
            segments.append((seg_start, i - 1, last_label))
            seg_start = i
            last_label = cur
    segments.append((seg_start, total_frames - 1, last_label))
    return segments


def uniform_sample_indices(start: int, end_inclusive: int, k: int) -> List[int]:
    """Sample k frame indices uniformly inside [start, end_inclusive],
    centred so that k=1 picks the middle frame."""
    length = end_inclusive - start + 1
    if length <= 0 or k <= 0:
        return []
    if k >= length:
        return list(range(start, end_inclusive + 1))
    # centred uniform sampling: ((i + 0.5) / k) * length
    offsets = (np.arange(k) + 0.5) * (length / k)
    idxs = (offsets.astype(int) + start).tolist()
    # deduplicate while preserving order (cheap safety for tiny segments)
    seen = set()
    result: List[int] = []
    for v in idxs:
        if v in seen:
            continue
        seen.add(v)
        result.append(v)
    return result


# =============================================================================
# Per-video processing
# =============================================================================
def process_video(
    video_path: Path,
    csv_path: Path,
    out_dir: Path,
    k_per_segment: int,
    min_seconds: float,
    max_seconds: float,
    jpg_quality: int,
    decode_chunk: int = 128,
    num_threads: int = 1,
) -> Tuple[int, str]:
    """Return (#images_written, status_message).

    Uses decord for random-access frame decoding: only the target frames
    are decoded, not the whole video stream.
    """
    try:
        vr = decord.VideoReader(str(video_path), num_threads=num_threads)
    except Exception as e:
        return 0, f"SKIP (decord open failed: {e}): {video_path.name}"

    fps = float(vr.get_avg_fps())
    total_frames = len(vr)
    if fps <= 0 or total_frames <= 0:
        return 0, (
            f"SKIP (bad metadata fps={fps}, frames={total_frames}): "
            f"{video_path.name}"
        )

    duration = total_frames / fps
    if min_seconds >= 0 and duration < min_seconds:
        return 0, (
            f"SKIP (duration {duration:.2f}s < min {min_seconds}s): "
            f"{video_path.name}"
        )
    if max_seconds >= 0 and duration > max_seconds:
        return 0, (
            f"SKIP (duration {duration:.2f}s > max {max_seconds}s): "
            f"{video_path.name}"
        )

    frame_event_map = read_frame_event_map(csv_path)
    segments = split_into_segments(frame_event_map, total_frames)

    target_to_meta: Dict[int, Tuple[int, str]] = {}
    for seg_idx, (s, e, label) in enumerate(segments):
        label_name = "event" if label == 1 else "normal"
        for f in uniform_sample_indices(s, e, k_per_segment):
            if 0 <= f < total_frames:
                target_to_meta[f] = (seg_idx, label_name)

    if not target_to_meta:
        return 0, f"SKIP (no sampleable frames): {video_path.name}"

    targets_sorted = sorted(target_to_meta.keys())
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    pbar = tqdm(
        total=len(targets_sorted),
        desc=f"  save {video_path.name[:40]}",
        unit="f",
        leave=False,
    )
    # Random-access decode in chunks (avoids huge contiguous buffers for
    # videos with hundreds of target frames).
    for cs in range(0, len(targets_sorted), decode_chunk):
        chunk_idxs = targets_sorted[cs:cs + decode_chunk]
        try:
            batch = vr.get_batch(chunk_idxs).asnumpy()  # (B, H, W, 3) RGB
        except Exception as e:
            pbar.close()
            return written, (
                f"PARTIAL {video_path.name}: decord get_batch failed "
                f"at chunk start {cs} ({e}); wrote={written}"
            )
        for k, frame_idx in enumerate(chunk_idxs):
            seg_idx, label_name = target_to_meta[frame_idx]
            out_name = (
                f"{video_path.stem}__seg{seg_idx:04d}_{label_name}"
                f"__f{frame_idx:07d}.jpg"
            )
            # decord returns RGB; cv2.imwrite expects BGR.
            bgr = cv2.cvtColor(batch[k], cv2.COLOR_RGB2BGR)
            ok = cv2.imwrite(
                str(out_dir / out_name),
                bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)],
            )
            if ok:
                written += 1
            pbar.update(1)
    pbar.close()

    n_event = sum(1 for s in segments if s[2] == 1)
    n_normal = len(segments) - n_event
    msg = (
        f"OK {video_path.name}: dur={duration:.1f}s frames={total_frames} "
        f"segs={len(segments)} (event={n_event}, normal={n_normal}) "
        f"targets={len(targets_sorted)} wrote={written}"
    )
    return written, msg


# =============================================================================
# Driver
# =============================================================================
def find_video_csv_pairs(
    input_dir: Path,
    recursive: bool,
) -> List[Tuple[Path, Path]]:
    if recursive:
        videos = [p for p in input_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    else:
        videos = [p for p in input_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS]
    videos.sort()
    pairs: List[Tuple[Path, Path]] = []
    missing: List[Path] = []
    for v in videos:
        csv_path = v.with_suffix(".csv")
        if csv_path.exists():
            pairs.append((v, csv_path))
        else:
            missing.append(v)
    if missing:
        print(f"[warn] {len(missing)} videos with no sibling .csv (skipped):")
        for p in missing[:10]:
            print(f"   - {p}")
        if len(missing) > 10:
            print(f"   ... and {len(missing) - 10} more")
    return pairs


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        raise NotADirectoryError(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_video_csv_pairs(in_dir, recursive=not args.no_recursive)
    print(f"[info] found {len(pairs)} (video, csv) pairs under {in_dir}")
    if not pairs:
        return

    total_written = 0
    skipped = 0
    outer = tqdm(pairs, desc="videos", unit="vid")
    for video_path, csv_path in outer:
        outer.set_postfix_str(video_path.name[:50])
        try:
            n, msg = process_video(
                video_path=video_path,
                csv_path=csv_path,
                out_dir=out_dir,
                k_per_segment=args.k,
                min_seconds=args.min_seconds,
                max_seconds=args.max_seconds,
                jpg_quality=args.jpg_quality,
                decode_chunk=args.decode_chunk,
                num_threads=args.decord_threads,
            )
        except Exception as e:
            n, msg = 0, f"ERR {video_path.name}: {e}"
        total_written += n
        if n == 0:
            skipped += 1
        tqdm.write(msg)
    outer.close()

    print(
        f"[done] wrote {total_written} images into {out_dir} "
        f"(processed={len(pairs)}, skipped={skipped})"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sample frames from labelled videos into a flat image dir."
    )
    p.add_argument("--input-dir", type=str, required=True,
                   help="Folder containing .mp4 videos and matching .csv "
                        "label files (same stem).")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Where to write the sampled .jpg images.")
    p.add_argument("--k", type=int, default=1,
                   help="Number of frames to sample per segment (uniform, "
                        "centred). Default: 1.")
    p.add_argument("--min-seconds", type=float, default=-1.0,
                   help="Skip videos shorter than this many seconds. "
                        "Use -1 to disable. Default: -1.")
    p.add_argument("--max-seconds", type=float, default=-1.0,
                   help="Skip videos longer than this many seconds. "
                        "Use -1 to disable. Default: -1.")
    p.add_argument("--no-recursive", action="store_true",
                   help="Only scan the top level of --input-dir.")
    p.add_argument("--jpg-quality", type=int, default=95,
                   help="JPEG quality (1-100). Default: 95.")
    p.add_argument("--decode-chunk", type=int, default=128,
                   help="decord batch size for random-access decode "
                        "(larger = less Python overhead, more RAM).")
    p.add_argument("--decord-threads", type=int, default=1,
                   help="Per-video decord decoder threads.")
    return p.parse_args()


if __name__ == "__main__":
    main()
