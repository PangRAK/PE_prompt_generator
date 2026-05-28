#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FAISS-based near-duplicate image remover.

Pipeline
--------
1. Walk --image-dir and collect every image path.
2. Extract a normalised image embedding for each image with a PE model
   on GPU (default: PE-Core-B16-224). Uses a DataLoader with multiple
   workers + AMP for speed.
3. Build a FAISS index over the embeddings (default: IndexFlatIP - exact
   inner-product = cosine similarity since embeddings are unit-norm).
4. For each image i (in original file order), look at its top-k nearest
   neighbours; if any neighbour j (j != i) with j already in the "kept"
   set has cosine similarity > --threshold, mark i as a duplicate.
   Otherwise, keep i.
5. Apply --action:
       report : write removed.txt and kept.txt (no on-disk change)
       move   : move duplicate files to --duplicates-dir
       delete : permanently delete duplicate files
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import core.vision_encoder.pe as pe  # noqa: E402
import core.vision_encoder.transforms as pe_transforms  # noqa: E402

# faiss-cpu is sufficient; we keep features on GPU only for extraction.
import faiss  # noqa: E402


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# =============================================================================
# Dataset
# =============================================================================
class ImagePathDataset(Dataset):
    def __init__(self, paths: List[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        try:
            img = Image.open(p).convert("RGB")
            return self.transform(img), idx, True
        except Exception:
            # Return a zero tensor placeholder; flagged via `ok=False`.
            return torch.zeros(3, 1, 1), idx, False


def collate_safe(batch):
    """Filter out failed-to-load items, then default-collate the rest."""
    good = [b for b in batch if b[2]]
    if not good:
        return None, None
    imgs = torch.stack([b[0] for b in good], dim=0)
    idxs = torch.tensor([b[1] for b in good], dtype=torch.long)
    return imgs, idxs


# =============================================================================
# Feature extraction
# =============================================================================
@torch.inference_mode()
def extract_features(
    paths: List[Path],
    model_name: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
) -> np.ndarray:
    """Return an (N, D) float32 numpy array of L2-normalised features."""
    print(f"[info] loading PE model: {model_name}")
    clip = pe.CLIP.from_config(model_name, pretrained=True).to(device).eval()
    image_size = clip.image_size
    transform = pe_transforms.get_image_transform(image_size)
    # We don't need text tower
    if hasattr(clip, "transformer"):
        del clip.transformer
    if hasattr(clip, "token_embedding"):
        del clip.token_embedding
    if hasattr(clip, "positional_embedding"):
        clip.positional_embedding = None  # type: ignore

    dataset = ImagePathDataset(paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_safe,
        persistent_workers=(num_workers > 0),
    )

    # Probe output dim with a tiny dummy forward
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    with torch.amp.autocast(device.type, enabled=use_amp):
        dim = int(clip.encode_image(dummy, normalize=True).shape[-1])
    feats = np.zeros((len(paths), dim), dtype=np.float32)
    failed_idxs: List[int] = []

    pbar = tqdm(total=len(paths), desc="extract", unit="img")
    for imgs, idxs in loader:
        if imgs is None:
            continue
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            out = clip.encode_image(imgs, normalize=True)
        out_np = out.float().detach().cpu().numpy()
        idx_np = idxs.numpy()
        feats[idx_np] = out_np
        pbar.update(int(idx_np.shape[0]))
    pbar.close()

    # Detect rows that never got written (all-zero) and mark as failed
    norms = np.linalg.norm(feats, axis=1)
    bad = np.where(norms < 1e-6)[0].tolist()
    if bad:
        print(f"[warn] {len(bad)} images failed to load; they will be kept as-is")
        failed_idxs.extend(bad)

    del clip
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return feats


# =============================================================================
# FAISS index + dedup
# =============================================================================
def build_index(feats: np.ndarray, kind: str, nlist: int) -> faiss.Index:
    n, d = feats.shape
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "ivf":
        # IVFFlat: fast approximate. nlist clusters; nprobe controls recall.
        quantizer = faiss.IndexFlatIP(d)
        nlist_eff = min(nlist, max(1, n // 39))
        index = faiss.IndexIVFFlat(quantizer, d, nlist_eff, faiss.METRIC_INNER_PRODUCT)
        index.train(feats)
    else:
        raise ValueError(f"unknown index kind: {kind}")
    index.add(feats)
    return index


def dedup_greedy(
    feats: np.ndarray,
    index: faiss.Index,
    threshold: float,
    topk: int,
    nprobe: int,
    search_batch: int,
) -> tuple[List[int], List[int], List[tuple[int, int, float]]]:
    """Greedy keep-first dedup. Returns (kept, removed, removed_links).

    removed_links: per removed image, (i, anchor_j, similarity).
    """
    n = feats.shape[0]
    if isinstance(index, faiss.IndexIVFFlat):
        index.nprobe = nprobe

    # Batched FAISS search for all queries. Output sims are inner products
    # (== cosine since features are normalised).
    all_D = np.empty((n, topk), dtype=np.float32)
    all_I = np.empty((n, topk), dtype=np.int64)
    pbar = tqdm(total=n, desc="search ", unit="q")
    for s in range(0, n, search_batch):
        e = min(n, s + search_batch)
        D, I = index.search(feats[s:e], topk)
        all_D[s:e] = D
        all_I[s:e] = I
        pbar.update(e - s)
    pbar.close()

    # Greedy keep-first.
    kept_flag = np.zeros(n, dtype=bool)
    kept_set: set[int] = set()
    removed: List[int] = []
    removed_links: List[tuple[int, int, float]] = []
    for i in tqdm(range(n), desc="dedup  ", unit="img"):
        neighbors = all_I[i]
        sims = all_D[i]
        dup_anchor = -1
        dup_sim = 0.0
        for j, s in zip(neighbors, sims):
            j = int(j)
            if j < 0 or j == i:
                continue
            if s <= threshold:
                # Neighbours come back sorted by similarity descending for
                # IP; once we drop below threshold we can stop.
                break
            if j in kept_set:
                dup_anchor = j
                dup_sim = float(s)
                break
        if dup_anchor >= 0:
            removed.append(i)
            removed_links.append((i, dup_anchor, dup_sim))
        else:
            kept_flag[i] = True
            kept_set.add(i)

    kept = np.where(kept_flag)[0].tolist()
    return kept, removed, removed_links


# =============================================================================
# IO
# =============================================================================
def collect_images(image_dir: Path, recursive: bool) -> List[Path]:
    if recursive:
        files = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    else:
        files = [p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def apply_action(
    paths: List[Path],
    removed: List[int],
    removed_links: List[tuple[int, int, float]],
    kept: List[int],
    action: str,
    duplicates_dir: Path | None,
    output_dir: Path,
    image_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    kept_path = output_dir / "kept.txt"
    removed_path = output_dir / "removed.txt"

    with open(kept_path, "w", encoding="utf-8") as f:
        for i in kept:
            f.write(f"{paths[i]}\n")
    with open(removed_path, "w", encoding="utf-8") as f:
        f.write("# removed_path\tanchor_path\tcosine_similarity\n")
        for i, j, s in removed_links:
            f.write(f"{paths[i]}\t{paths[j]}\t{s:.6f}\n")
    print(f"[info] wrote {kept_path}")
    print(f"[info] wrote {removed_path}")

    if action == "report":
        return
    if action == "move":
        if duplicates_dir is None:
            raise ValueError("--duplicates-dir is required for --action move")
        duplicates_dir.mkdir(parents=True, exist_ok=True)
        for i in tqdm(removed, desc="move   ", unit="img"):
            src = paths[i]
            # Preserve relative path under image_dir to avoid collisions.
            try:
                rel = src.relative_to(image_dir)
            except ValueError:
                rel = Path(src.name)
            dst = duplicates_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        return
    if action == "delete":
        for i in tqdm(removed, desc="delete ", unit="img"):
            try:
                paths[i].unlink()
            except FileNotFoundError:
                pass
        return
    raise ValueError(f"unknown action: {action}")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    image_dir = Path(args.image_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(args.image_dir)

    t0 = time.time()
    paths = collect_images(image_dir, recursive=not args.no_recursive)
    print(f"[info] found {len(paths)} images under {image_dir}")
    if not paths:
        return

    t1 = time.time()
    feats = extract_features(
        paths=paths,
        model_name=args.model,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
    )
    t2 = time.time()
    print(
        f"[info] extracted features {feats.shape} in {t2 - t1:.1f}s "
        f"({len(paths) / max(1e-6, t2 - t1):.1f} img/s)"
    )

    # FAISS uses contiguous float32.
    feats = np.ascontiguousarray(feats, dtype=np.float32)
    index = build_index(feats, kind=args.index, nlist=args.nlist)
    t3 = time.time()
    print(f"[info] built '{args.index}' index in {t3 - t2:.1f}s")

    kept, removed, removed_links = dedup_greedy(
        feats=feats,
        index=index,
        threshold=args.threshold,
        topk=args.topk,
        nprobe=args.nprobe,
        search_batch=args.search_batch,
    )
    t4 = time.time()
    print(
        f"[info] dedup done in {t4 - t3:.1f}s: kept={len(kept)} "
        f"removed={len(removed)} (threshold={args.threshold})"
    )

    apply_action(
        paths=paths,
        removed=removed,
        removed_links=removed_links,
        kept=kept,
        action=args.action,
        duplicates_dir=Path(args.duplicates_dir) if args.duplicates_dir else None,
        output_dir=Path(args.output_dir),
        image_dir=image_dir,
    )
    t5 = time.time()
    print(
        f"[done] action='{args.action}' completed in {t5 - t4:.1f}s "
        f"(total {t5 - t0:.1f}s)"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Remove near-duplicate images using FAISS over PE features."
    )
    p.add_argument("--image-dir", type=str, required=True,
                   help="Folder of candidate images.")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Where to write kept.txt and removed.txt.")
    p.add_argument("--no-recursive", action="store_true")

    # Model / extraction
    p.add_argument("--model", type=str, default="PE-Core-B16-224",
                   help="PE model used as the embedding backbone.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--no-amp", action="store_true",
                   help="Disable autocast mixed precision during extraction.")

    # FAISS / dedup
    p.add_argument("--index", type=str, default="flat",
                   choices=["flat", "ivf"],
                   help="flat = exact IndexFlatIP, ivf = approximate IVFFlat.")
    p.add_argument("--nlist", type=int, default=4096,
                   help="IVF: number of coarse clusters (clipped by N/39).")
    p.add_argument("--nprobe", type=int, default=32,
                   help="IVF: number of clusters to probe at query time.")
    p.add_argument("--topk", type=int, default=20,
                   help="Top-k neighbours considered per image for dedup. "
                        "Increase if many tight clusters exist.")
    p.add_argument("--search-batch", type=int, default=4096,
                   help="Batch size for FAISS search queries.")
    p.add_argument("--threshold", type=float, default=0.95,
                   help="Cosine similarity > threshold means duplicate. "
                        "Typical range: 0.90 - 0.98.")

    # Action
    p.add_argument("--action", type=str, default="report",
                   choices=["report", "move", "delete"],
                   help="report = write txt only; move = relocate duplicates; "
                        "delete = unlink duplicates from disk.")
    p.add_argument("--duplicates-dir", type=str, default=None,
                   help="Destination for --action move.")

    return p.parse_args()


if __name__ == "__main__":
    main()
