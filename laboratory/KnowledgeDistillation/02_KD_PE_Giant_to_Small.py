#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Knowledge Distillation: PE-Giant (teacher) -> PE-Small (student)

This is the FULL FINETUNE variant (no LoRA). The student is trained using
the PE official-repo downstream task finetuning recipe: load the student's
pretrained weights (either the default HF checkpoint via `from_config`, or
an explicit checkpoint passed through `--finetune`) and train all parameters
of the selected tower(s).

Distillation signal
-------------------
For each image and a fixed set of N prompts (loaded from a CSV file):
    sim_T = teacher.image_feat @ teacher.text_feat^T   (1 x N)
    sim_S = student.image_feat @ student.text_feat^T   (1 x N)

The student is trained so that its similarity distribution matches the
teacher's. Two complementary losses are used:

1. Distribution loss (shape-of-the-distribution matching, per category)
   The prompts CSV carries a `class` column. We group the N prompts by
   that class id and, WITHIN each category, sort the teacher and student
   similarities along the prompt axis and take an elementwise MSE. This
   is the 1D Wasserstein-1 distance between the two empirical
   distributions (no parametric / Gaussian assumption). Per-category
   losses are averaged with equal weight so small classes are not
   drowned out by large ones.

2. Point-wise loss (per-prompt similarity matching)
   For every prompt index i, force sim_S[i] -> sim_T[i] via MSE.

The total loss is:
    loss = lambda * dist_loss + (1 - lambda) * pointwise_loss

Training granularity
--------------------
Three modes (use --train-target):
    * vision : finetune only the student's vision tower
    * text   : finetune only the student's text tower
    * both   : finetune both towers
Teacher (Giant) is always frozen and in eval mode.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.tensorboard import SummaryWriter

# Make the perception_models repo importable when this script is run from
# anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import core.vision_encoder.pe as pe  # noqa: E402
import core.vision_encoder.transforms as pe_transforms  # noqa: E402


# =============================================================================
# Data
# =============================================================================
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_prompts_from_csv(csv_path: str) -> Tuple[List[str], List[int]]:
    """Load prompts and (optional) class labels from a CSV.

    The CSV must have a 'prompt' column. A class column is searched under the
    names 'class', 'category', 'label' (first match wins); if none exists,
    every prompt is assigned class 0. Returns (prompts, classes) aligned by
    index.
    """
    if not Path(csv_path).exists():
        raise FileNotFoundError(csv_path)
    prompts: List[str] = []
    classes: List[int] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "prompt" not in reader.fieldnames:
            raise ValueError(
                f"CSV {csv_path} has no 'prompt' column "
                f"(columns: {reader.fieldnames})"
            )
        class_col = next(
            (c for c in ("class", "category", "label")
             if c in reader.fieldnames),
            None,
        )
        for row in reader:
            p = (row.get("prompt") or "").strip()
            if not p:
                continue
            prompts.append(p)
            if class_col is None:
                classes.append(0)
            else:
                raw = (row.get(class_col) or "").strip()
                try:
                    classes.append(int(raw))
                except ValueError:
                    classes.append(0)
    if not prompts:
        raise ValueError(f"no valid prompts found in {csv_path}")
    return prompts, classes


def build_category_index_groups(
    classes: List[int],
    device: torch.device,
    min_count: int,
) -> Tuple[List[torch.Tensor], List[int], List[int]]:
    """Group prompt indices by class id for per-category distribution matching."""
    by_class: dict[int, List[int]] = {}
    for i, c in enumerate(classes):
        by_class.setdefault(c, []).append(i)
    groups: List[torch.Tensor] = []
    kept_ids: List[int] = []
    kept_sizes: List[int] = []
    dropped: List[Tuple[int, int]] = []
    for c in sorted(by_class.keys()):
        idxs = by_class[c]
        if len(idxs) < min_count:
            dropped.append((c, len(idxs)))
            continue
        groups.append(torch.tensor(idxs, dtype=torch.long, device=device))
        kept_ids.append(c)
        kept_sizes.append(len(idxs))
    if dropped:
        print(
            f"[warn] dropped sparse categories (count < {min_count}): "
            + ", ".join(f"class {c}:n={n}" for c, n in dropped)
        )
    if not groups:
        raise RuntimeError(
            "no categories survived the sparsity filter; "
            "lower --min-prompts-per-cat or check the CSV class column"
        )
    return groups, kept_ids, kept_sizes


class ImageFolderDataset(Dataset):
    """Recursively collects images under a folder and returns
    (teacher_input_tensor, student_input_tensor) per item."""

    def __init__(
        self,
        image_dir: str,
        teacher_transform,
        student_transform,
        recursive: bool = True,
    ):
        root = Path(image_dir)
        if not root.exists():
            raise FileNotFoundError(image_dir)
        if recursive:
            files = [
                p for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            ]
        else:
            files = [
                p for p in root.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            ]
        files.sort()
        if not files:
            raise RuntimeError(f"no images found under {image_dir}")
        self.files = files
        self.t_tf = teacher_transform
        self.s_tf = student_transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        img = Image.open(path).convert("RGB")
        return self.t_tf(img), self.s_tf(img), str(path)


# =============================================================================
# Losses
# =============================================================================
def distribution_loss(
    sim_t: torch.Tensor,
    sim_s: torch.Tensor,
    cat_groups: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Per-category 1D Wasserstein-1 (sorted-MSE) between teacher and student
    similarity distributions."""
    if cat_groups is None:
        st_sorted, _ = sim_t.sort(dim=-1)
        ss_sorted, _ = sim_s.sort(dim=-1)
        return F.mse_loss(ss_sorted, st_sorted)

    parts: List[torch.Tensor] = []
    for idx in cat_groups:
        st = sim_t.index_select(dim=-1, index=idx)
        ss = sim_s.index_select(dim=-1, index=idx)
        st_sorted, _ = st.sort(dim=-1)
        ss_sorted, _ = ss.sort(dim=-1)
        parts.append(F.mse_loss(ss_sorted, st_sorted))
    return torch.stack(parts).mean()


def pointwise_loss(sim_t: torch.Tensor, sim_s: torch.Tensor) -> torch.Tensor:
    """Per-prompt similarity matching (MSE over all (image, prompt) pairs)."""
    return F.mse_loss(sim_s, sim_t)


def combine_losses(
    d_loss: torch.Tensor,
    p_loss: torch.Tensor,
    mode: str,
    lambda_dist: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, float, float]:
    """Combine distribution and pointwise losses.

    mode='fixed':
        loss = lambda_dist * d_loss + (1 - lambda_dist) * p_loss

    mode='adaptive':
        Weight each loss by its DETACHED magnitude proportionally, so the
        currently-larger loss pulls the total in its direction:
            w_d = d.detach() / (d.detach() + p.detach() + eps)
            w_p = p.detach() / (d.detach() + p.detach() + eps)
            loss = w_d * d_loss + w_p * p_loss
        Weights are detached so backprop treats them as constants —
        otherwise gradients would flow through the magnitude-ratio
        division and the objective would no longer be a simple weighted
        sum of d_loss and p_loss.

    Returns (loss, w_d_float, w_p_float). The two floats are the actual
    weights applied at this step, intended for logging.
    """
    if mode == "fixed":
        w_d = float(lambda_dist)
        w_p = 1.0 - w_d
        return w_d * d_loss + w_p * p_loss, w_d, w_p
    if mode == "adaptive":
        d_val = d_loss.detach()
        p_val = p_loss.detach()
        total = d_val + p_val + eps
        w_d = d_val / total
        w_p = p_val / total
        loss = w_d * d_loss + w_p * p_loss
        return loss, float(w_d), float(w_p)
    raise ValueError(
        f"unknown lambda mode: {mode!r} (expected 'fixed' or 'adaptive')"
    )


# =============================================================================
# Model building
# =============================================================================
@dataclass
class BuiltModel:
    clip: nn.Module
    image_size: int
    context_length: int
    tokenizer: "pe_transforms.SimpleTokenizer"
    image_transform: object


def build_pe_model(name: str, device: torch.device) -> BuiltModel:
    """Load a Perception Encoder CLIP model by name (e.g. PE-Core-G14-448)."""
    available = pe.CLIP.available_configs()
    if name not in available:
        raise ValueError(f"unknown PE config '{name}'. available: {available}")
    clip = pe.CLIP.from_config(name, pretrained=True)
    clip = clip.to(device)
    image_size = clip.image_size
    context_length = int(clip.context_length)
    tokenizer = pe_transforms.get_text_tokenizer(context_length)
    image_transform = pe_transforms.get_image_transform(image_size)
    return BuiltModel(
        clip=clip,
        image_size=image_size,
        context_length=context_length,
        tokenizer=tokenizer,
        image_transform=image_transform,
    )


def load_finetune_checkpoint(clip: nn.Module, ckpt_path: str) -> None:
    """Load a checkpoint into the student CLIP for downstream finetuning.

    Follows the PE official-repo `--finetune` pattern: accept either a raw
    state_dict or a dict with a 'model'/'state_dict' key, and load with
    strict=False so that missing/extra keys (e.g. attention pooler heads
    introduced by downstream tasks) are tolerated.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    else:
        state_dict = ckpt
    missing, unexpected = clip.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[finetune] missing keys ({len(missing)}): {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[finetune] unexpected keys ({len(unexpected)}): {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")
    print(f"[finetune] loaded student weights from {ckpt_path}")


def set_trainable(clip: nn.Module, train_target: str) -> List[nn.Parameter]:
    """Freeze the tower(s) that are NOT being finetuned and return the
    list of trainable parameters. Vision/text/both follows the same naming
    convention as the LoRA version (visual.* is the vision tower; everything
    else on the CLIP root is the text tower)."""
    train_vision = train_target in ("vision", "both")
    train_text = train_target in ("text", "both")
    for name, p in clip.named_parameters():
        is_visual = name.startswith("visual")
        if is_visual:
            p.requires_grad = train_vision
        else:
            p.requires_grad = train_text
    trainable = [p for p in clip.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(
            f"no trainable parameters for train_target={train_target}"
        )
    total = sum(p.numel() for p in clip.parameters())
    trainable_n = sum(p.numel() for p in trainable)
    print(
        f"[info] trainable params: {trainable_n:,} / {total:,} "
        f"({100.0 * trainable_n / total:.2f}%)"
    )
    return trainable


# =============================================================================
# Training loop
# =============================================================================
def encode_texts(
    clip: nn.Module,
    tokens: torch.Tensor,
    train_text: bool,
    device: torch.device,
) -> torch.Tensor:
    """Run text encoding; gradient flow only if text tower is being trained."""
    if train_text:
        feats = clip.encode_text(tokens.to(device), normalize=True)
    else:
        with torch.no_grad():
            feats = clip.encode_text(tokens.to(device), normalize=True)
    return feats


@torch.no_grad()
def encode_text_chunked(
    clip: nn.Module,
    tokens: torch.Tensor,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode a (possibly huge) token tensor in chunks under no_grad."""
    tokens = tokens.to(device)
    if chunk_size <= 0 or tokens.shape[0] <= chunk_size:
        return clip.encode_text(tokens, normalize=True)
    feats_list = []
    for start in range(0, tokens.shape[0], chunk_size):
        end = min(start + chunk_size, tokens.shape[0])
        feats_list.append(clip.encode_text(tokens[start:end], normalize=True))
    return torch.cat(feats_list, dim=0)


def encode_images(
    clip: nn.Module,
    images: torch.Tensor,
    train_vision: bool,
) -> torch.Tensor:
    """Run image encoding; gradient flow only if vision tower is being trained."""
    if train_vision:
        feats = clip.encode_image(images, normalize=True)
    else:
        with torch.no_grad():
            feats = clip.encode_image(images, normalize=True)
    return feats


def save_checkpoint(clip: nn.Module, path: Path) -> None:
    """Save the student CLIP's full state_dict in the PE finetune format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": clip.state_dict()}, path)


@torch.no_grad()
def evaluate(
    student: nn.Module,
    teacher_clip: nn.Module,
    loader: DataLoader,
    teacher_text_feats: torch.Tensor,
    student_text_feats_cached: Optional[torch.Tensor],
    student_tokens: torch.Tensor,
    cat_groups: List[torch.Tensor],
    lambda_mode: str,
    lambda_dist: float,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float]:
    """Run one validation pass. Combines dist/point losses with the SAME
    `combine_losses` logic used at train time so the val curve is directly
    comparable to the train curve.

    Returns (mean_total, mean_dist, mean_point) losses.
    """
    student.eval()
    loss_sum = dist_sum = point_sum = 0.0
    batches = 0
    for t_img, s_img, _paths in loader:
        t_img = t_img.to(device, non_blocking=True)
        s_img = s_img.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            t_img_feats = teacher_clip.encode_image(t_img, normalize=True)
            sim_t = t_img_feats @ teacher_text_feats.T

            s_img_feats = student.encode_image(s_img, normalize=True)
            if student_text_feats_cached is not None:
                s_text_feats = student_text_feats_cached
            else:
                s_text_feats = student.encode_text(
                    student_tokens.to(device), normalize=True
                )
            sim_s = s_img_feats @ s_text_feats.T

            d_loss = distribution_loss(
                sim_t.float(), sim_s.float(), cat_groups=cat_groups
            )
            p_loss = pointwise_loss(sim_t.float(), sim_s.float())
            loss, _, _ = combine_losses(
                d_loss, p_loss, mode=lambda_mode, lambda_dist=lambda_dist
            )

        loss_sum += float(loss)
        dist_sum += float(d_loss)
        point_sum += float(p_loss)
        batches += 1

    n = max(1, batches)
    return loss_sum / n, dist_sum / n, point_sum / n


def train(args: argparse.Namespace) -> None:
    # Reproducibility ---------------------------------------------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models ------------------------------------------------------------------
    print(f"[info] Available PE configs: {pe.CLIP.available_configs()}")
    print(f"[info] Loading teacher: {args.teacher_model}")
    teacher = build_pe_model(args.teacher_model, device)
    teacher.clip.eval()
    for p in teacher.clip.parameters():
        p.requires_grad = False

    print(f"[info] Loading student: {args.student_model}")
    student = build_pe_model(args.student_model, device)
    if args.finetune:
        load_finetune_checkpoint(student.clip, args.finetune)

    train_vision = args.train_target in ("vision", "both")
    train_text = args.train_target in ("text", "both")
    trainable_params = set_trainable(student.clip, args.train_target)
    student.clip.train()

    # Prompts -----------------------------------------------------------------
    prompts, classes = load_prompts_from_csv(args.prompt_csv)
    print(f"[info] Loaded {len(prompts)} prompts from {args.prompt_csv}")
    teacher_tokens = teacher.tokenizer(prompts).to(device)
    student_tokens = student.tokenizer(prompts).to(device)

    cat_groups, kept_class_ids, kept_sizes = build_category_index_groups(
        classes, device=device, min_count=args.min_prompts_per_cat,
    )
    print(
        f"[info] distribution loss is per-category over "
        f"{len(cat_groups)} class(es); counts={{"
        + ", ".join(f"{c}:{n}" for c, n in zip(kept_class_ids, kept_sizes))
        + "}}"
    )

    teacher_text_feats = encode_text_chunked(
        teacher.clip, teacher_tokens,
        chunk_size=args.text_chunk_size, device=device,
    )
    print(f"[info] Teacher text features: {tuple(teacher_text_feats.shape)}")

    if not train_text:
        student_text_feats_cached = encode_text_chunked(
            student.clip, student_tokens,
            chunk_size=args.text_chunk_size, device=device,
        )
        print(
            f"[info] Student text features (cached): "
            f"{tuple(student_text_feats_cached.shape)}"
        )
    else:
        student_text_feats_cached = None

    # Data --------------------------------------------------------------------
    dataset = ImageFolderDataset(
        image_dir=args.image_dir,
        teacher_transform=teacher.image_transform,
        student_transform=student.image_transform,
        recursive=not args.no_recursive,
    )
    print(f"[info] Dataset size: {len(dataset)} images from {args.image_dir}")

    # Train / valid split (random, deterministic via seed) --------------------
    if not (0.0 <= args.valid_ratio < 1.0):
        raise ValueError(f"--valid-ratio must be in [0, 1), got {args.valid_ratio}")
    n_total = len(dataset)
    n_valid = int(round(n_total * args.valid_ratio)) if args.valid_ratio > 0 else 0
    n_train = n_total - n_valid
    if args.valid_ratio > 0 and (n_train == 0 or n_valid == 0):
        raise RuntimeError(
            f"split produced empty subset (train={n_train}, valid={n_valid}); "
            f"adjust --valid-ratio for dataset size {n_total}"
        )
    if n_valid > 0:
        gen = torch.Generator().manual_seed(args.seed)
        train_set, valid_set = random_split(dataset, [n_train, n_valid], generator=gen)
        print(f"[info] split: train={n_train}, valid={n_valid} (ratio={args.valid_ratio})")
    else:
        train_set, valid_set = dataset, None
        print(f"[info] no validation split (--valid-ratio=0); train={n_train}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    valid_loader = (
        DataLoader(
            valid_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        if valid_set is not None else None
    )

    # Optimizer ---------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Output dir --------------------------------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_f = open(log_path, "w", encoding="utf-8")

    args_path = out_dir / "args.json"
    with open(args_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    print(f"[info] saved args snapshot -> {args_path}")

    tb_dir = out_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)
    tb_writer = SummaryWriter(log_dir=str(tb_dir))
    print(
        f"[info] TensorBoard logs -> {tb_dir} "
        f"(view with: tensorboard --logdir {tb_dir})"
    )

    global_step = 0
    best_loss = float("inf")
    best_epoch = -1
    best_ckpt = out_dir / "best.pth"
    for epoch in range(args.epochs):
        epoch_loss_sum = 0.0
        epoch_dist_sum = 0.0
        epoch_point_sum = 0.0
        epoch_batches = 0
        student.clip.train()
        for batch_idx, (t_img, s_img, _paths) in enumerate(train_loader):
            t_img = t_img.to(device, non_blocking=True)
            s_img = s_img.to(device, non_blocking=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp):
                    t_img_feats = teacher.clip.encode_image(t_img, normalize=True)
                    sim_t = t_img_feats @ teacher_text_feats.T

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                s_img_feats = encode_images(
                    student.clip, s_img, train_vision=train_vision
                )
                if student_text_feats_cached is not None:
                    s_text_feats = student_text_feats_cached
                else:
                    s_text_feats = encode_texts(
                        student.clip, student_tokens,
                        train_text=train_text, device=device,
                    )
                sim_s = s_img_feats @ s_text_feats.T

                d_loss = distribution_loss(
                    sim_t.float(), sim_s.float(),
                    cat_groups=cat_groups,
                )
                p_loss = pointwise_loss(sim_t.float(), sim_s.float())
                loss, w_d, w_p = combine_losses(
                    d_loss, p_loss,
                    mode=args.lambda_mode,
                    lambda_dist=args.lambda_dist,
                )

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1

            loss_val = float(loss.detach())
            d_loss_val = float(d_loss.detach())
            p_loss_val = float(p_loss.detach())
            epoch_loss_sum += loss_val
            epoch_dist_sum += d_loss_val
            epoch_point_sum += p_loss_val
            epoch_batches += 1

            tb_writer.add_scalar("loss/total", loss_val, global_step)
            tb_writer.add_scalar("loss/dist", d_loss_val, global_step)
            tb_writer.add_scalar("loss/point", p_loss_val, global_step)
            tb_writer.add_scalar("loss/weight_dist", w_d, global_step)
            tb_writer.add_scalar("loss/weight_point", w_p, global_step)
            tb_writer.add_scalar(
                "lr", optimizer.param_groups[0]["lr"], global_step
            )
            tb_writer.add_scalar("epoch", epoch, global_step)

            if global_step % args.log_every == 0 or batch_idx == 0:
                msg = {
                    "epoch": epoch,
                    "step": global_step,
                    "batch": batch_idx,
                    "loss": loss_val,
                    "dist_loss": d_loss_val,
                    "point_loss": p_loss_val,
                    "lr": optimizer.param_groups[0]["lr"],
                }
                print(
                    f"[ep {epoch} step {global_step}] "
                    f"loss={msg['loss']:.5f} "
                    f"dist={msg['dist_loss']:.5f} "
                    f"point={msg['point_loss']:.5f} "
                    f"lr={msg['lr']:.2e}"
                )
                log_f.write(json.dumps(msg) + "\n")
                log_f.flush()

        # Checkpoint per epoch ---------------------------------------------
        ckpt_path = out_dir / f"epoch_{epoch:03d}.pth"
        save_checkpoint(student.clip, ckpt_path)
        print(f"[info] saved checkpoint -> {ckpt_path}")

        train_mean_loss = epoch_loss_sum / max(1, epoch_batches)
        train_mean_dist = epoch_dist_sum / max(1, epoch_batches)
        train_mean_point = epoch_point_sum / max(1, epoch_batches)
        tb_writer.add_scalar("epoch_loss/train_total", train_mean_loss, epoch)
        tb_writer.add_scalar("epoch_loss/train_dist", train_mean_dist, epoch)
        tb_writer.add_scalar("epoch_loss/train_point", train_mean_point, epoch)
        print(
            f"[info] epoch {epoch} train_loss={train_mean_loss:.5f} "
            f"(dist={train_mean_dist:.5f} point={train_mean_point:.5f})"
        )

        # Validation -------------------------------------------------------
        if valid_loader is not None:
            val_mean_loss, val_mean_dist, val_mean_point = evaluate(
                student=student.clip,
                teacher_clip=teacher.clip,
                loader=valid_loader,
                teacher_text_feats=teacher_text_feats,
                student_text_feats_cached=student_text_feats_cached,
                student_tokens=student_tokens,
                cat_groups=cat_groups,
                lambda_mode=args.lambda_mode,
                lambda_dist=args.lambda_dist,
                device=device,
                use_amp=use_amp,
            )
            tb_writer.add_scalar("epoch_loss/valid_total", val_mean_loss, epoch)
            tb_writer.add_scalar("epoch_loss/valid_dist", val_mean_dist, epoch)
            tb_writer.add_scalar("epoch_loss/valid_point", val_mean_point, epoch)
            print(
                f"[info] epoch {epoch} valid_loss={val_mean_loss:.5f} "
                f"(dist={val_mean_dist:.5f} point={val_mean_point:.5f})"
            )
            log_f.write(json.dumps({
                "epoch": epoch,
                "train_loss": train_mean_loss,
                "train_dist_loss": train_mean_dist,
                "train_point_loss": train_mean_point,
                "valid_loss": val_mean_loss,
                "valid_dist_loss": val_mean_dist,
                "valid_point_loss": val_mean_point,
            }) + "\n")
            log_f.flush()
            selection_loss = val_mean_loss
            selection_metric = "epoch_mean_valid_loss"
        else:
            selection_loss = train_mean_loss
            selection_metric = "epoch_mean_train_loss"
            val_mean_loss = val_mean_dist = val_mean_point = None

        if selection_loss < best_loss:
            best_loss = selection_loss
            best_epoch = epoch
            shutil.copyfile(ckpt_path, best_ckpt)
            best_info = {
                "best_epoch": best_epoch,
                "best_loss": best_loss,
                "train_mean_loss": train_mean_loss,
                "train_mean_dist_loss": train_mean_dist,
                "train_mean_point_loss": train_mean_point,
                "valid_mean_loss": val_mean_loss,
                "valid_mean_dist_loss": val_mean_dist,
                "valid_mean_point_loss": val_mean_point,
                "source_ckpt": ckpt_path.name,
                "selection_metric": selection_metric,
            }
            with open(out_dir / "best_info.json", "w", encoding="utf-8") as f:
                json.dump(best_info, f, indent=2)
            print(
                f"[info] new best epoch={best_epoch} loss={best_loss:.5f} "
                f"-> {best_ckpt}"
            )

    log_f.close()
    tb_writer.close()
    print(f"[done] training finished. logs: {log_path}")
    print(f"[done] tensorboard logs: {tb_dir}")
    if best_epoch >= 0:
        print(
            f"[done] best epoch={best_epoch} mean_loss={best_loss:.5f} "
            f"-> {best_ckpt}"
        )


# =============================================================================
# CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Knowledge Distillation from PE-Giant to PE-Small via "
                    "similarity-distribution + point-wise matching "
                    "(full downstream finetune; no LoRA)."
    )
    # Models
    p.add_argument("--teacher-model", type=str, default="PE-Core-G14-448",
                   help="Teacher PE model name (frozen).")
    p.add_argument("--student-model", type=str, default="PE-Core-B16-224",
                   help="Student PE model name (fully finetuned).")
    p.add_argument("--finetune", type=str, default="",
                   help="Optional path to a student checkpoint (.pth) to "
                        "load before finetuning. Follows the PE official "
                        "repo's --finetune convention; loaded with "
                        "strict=False. Empty = use HF pretrained weights "
                        "from --student-model.")

    # Data
    p.add_argument("--image-dir", type=str, required=True,
                   help="Directory containing training images.")
    p.add_argument("--prompt-csv", type=str, required=True,
                   help="CSV file with a 'prompt' column.")
    p.add_argument("--no-recursive", action="store_true",
                   help="Disable recursive image search.")
    p.add_argument("--valid-ratio", type=float, default=0.1,
                   help="Fraction of images to hold out as a validation set "
                        "(0 disables validation; split is deterministic "
                        "via --seed).")

    # Training scope
    p.add_argument("--train-target", type=str, default="vision",
                   choices=["vision", "text", "both"],
                   help="Which tower of the student to finetune.")

    # Optimisation
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true",
                   help="Enable CUDA autocast mixed precision.")
    p.add_argument("--seed", type=int, default=42)

    # Loss balancing
    p.add_argument("--lambda-mode", type=str, default="adaptive",
                   choices=["fixed", "adaptive"],
                   help="How to combine distribution and pointwise losses. "
                        "'fixed' uses --lambda-dist as a constant weight on "
                        "dist (point gets 1 - lambda). 'adaptive' weights "
                        "each loss by its detached magnitude proportionally "
                        "so the currently-larger loss pulls more. "
                        "--lambda-dist is ignored in 'adaptive' mode.")
    p.add_argument("--lambda-dist", type=float, default=0.5,
                   help="Weight of distribution loss in 'fixed' --lambda-mode "
                        "(point-wise gets 1 - lambda). Ignored when "
                        "--lambda-mode is 'adaptive'.")
    p.add_argument("--min-prompts-per-cat", type=int, default=2,
                   help="Drop a category entirely if it has fewer than this "
                        "many prompts.")

    # IO
    p.add_argument("--output-dir", type=str, required=True,
                   help="Directory to write checkpoints and logs into.")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--text-chunk-size", type=int, default=256,
                   help="Chunk size for one-shot text encoding (teacher "
                        "always, student when its text tower is frozen).")

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
