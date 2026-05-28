import time
import os
import sys
import json
import statistics
from typing import Tuple
from collections import defaultdict, deque

# 이 스크립트는 원래 /workspace/sangrak/perception_models 에서 실행되도록 작성됨.
# laboratory/ 하위에서 실행하더라도 동일하게 동작하도록 작업 디렉토리를 프로젝트 루트로 고정.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if os.getcwd() != PROJECT_ROOT:
    os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torchvision
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import argparse
import math

import utils.utils as utils
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
from utils.trt_load import TRTInference
from utils.trt_utils import preprocess_image
from download.model_setup import setup_model_and_engine

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 카테고리별 색상 (utils.GRAPH_COLOR_MAP / draw color_map과 동일하게 유지)
CATEGORY_COLOR_MAP = {
    0: (255, 255, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (0, 0, 255),
    4: (210, 105, 30),
    5: (127, 127, 127),
}

NORMAL_CATEGORY_ID = 0


def compute_std_iou(mean_a: float, std_a: float, mean_b: float, std_b: float) -> float:
    """
    1D 구간 [mean-std, mean+std] 두 개의 IoU.
    교집합/합집합 모두 0이거나, 두 구간이 겹치지 않으면 0.0 반환.
    """
    lo_a, hi_a = mean_a - std_a, mean_a + std_a
    lo_b, hi_b = mean_b - std_b, mean_b + std_b
    inter = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    union = (hi_a - lo_a) + (hi_b - lo_b) - inter
    return float(inter / union) if union > 0 else 0.0


def compute_hist_iou(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """
    동일한 bin edges를 가진 두 히스토그램(비율 정규화 권장)의 면적 기반 IoU.
    교집합 = sum(min), 합집합 = sum(max). 두 분포가 완전히 분리되면 0.
    """
    if hist_a is None or hist_b is None:
        return 0.0
    inter = float(np.minimum(hist_a, hist_b).sum())
    union = float(np.maximum(hist_a, hist_b).sum())
    return (inter / union) if union > 0 else 0.0


def _to_chw(frame: torch.Tensor) -> torch.Tensor:
    """(H,W,C) 또는 (C,H,W) 텐서를 (C,H,W)로 강제 변환."""
    if frame.ndim != 3:
        raise ValueError("frame must be 3D.")
    if frame.shape[0] in (1, 3, 4):
        return frame.contiguous()
    if frame.shape[-1] in (1, 3, 4):
        return frame.permute(2, 0, 1).contiguous()
    raise ValueError("frame must be (C,H,W) or (H,W,C).")


def torch_crop_region(frame: torch.Tensor, poly_np: np.array, pad_color: Tuple[int] = (114, 114, 114)) -> torch.Tensor:
    """ROI의 bounding box로 잘라낸 뒤, 잘라낸 crop 내부에서 ROI 바깥(~mask)을 pad_color로 채움."""
    chw = _to_chw(frame)
    C, H, W = chw.shape
    device, dtype = chw.device, chw.dtype

    poly = np.asarray(poly_np, dtype=np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2:
        raise ValueError("region polygon must have shape (N,2)")

    x_min = int(np.floor(max(0, poly[:, 0].min())))
    y_min = int(np.floor(max(0, poly[:, 1].min())))
    x_max = int(np.ceil(min(float(W - 1), poly[:, 0].max())))
    y_max = int(np.ceil(min(float(H - 1), poly[:, 1].max())))
    if x_max < x_min or y_max < y_min:
        return chw

    crop = chw[:, y_min:y_max + 1, x_min:x_max + 1].clone()
    h, w = crop.shape[1], crop.shape[2]

    poly_x = torch.as_tensor(poly[:, 0] - x_min, device=device, dtype=torch.float32)
    poly_y = torch.as_tensor(poly[:, 1] - y_min, device=device, dtype=torch.float32)
    n = poly_x.numel()

    xs = torch.arange(w, device=device, dtype=torch.float32)
    ys = torch.arange(h, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing='xy')
    px = grid_x.reshape(-1)
    py = grid_y.reshape(-1)

    inside = torch.zeros_like(px, dtype=torch.bool)
    xj, yj = poly_x[-1], poly_y[-1]
    eps = 1e-12
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi + eps) + xi)
        inside ^= cond
        xj, yj = xi, yi
    mask = inside.reshape(h, w)

    bg = torch.tensor(pad_color, device=device, dtype=dtype)
    if C == 1:
        crop[0][~mask] = bg[0]
    else:
        for c in range(min(C, 3)):
            crop[c][~mask] = bg[c]

    return crop


# ============================================================================
# 알림 로직 (그대로 유지)
# ============================================================================
class PEEventStateManager:
    def __init__(self, categories, queue_size=4, threshold=2):
        self.queue_size = queue_size
        self.threshold = threshold
        self.duration_queue = {cat: deque([0]*queue_size, maxlen=self.queue_size) for cat in categories}

    def update(self, predicts):
        alarms = []
        for cat, dq in self.duration_queue.items():
            dq.append(1 if cat in predicts and cat != 0 else 0)
            if sum(dq) >= self.threshold:
                alarms.append(cat)
        return alarms
# ============================================================================


def render_class_normal_event_panel(
    class_id: int,
    class_name: str,
    normal_scores: np.ndarray,
    event_scores: np.ndarray,
    width: int,
    height: int,
    num_bins: int = 80,
    iou_value: float = None,
    overlap_std: tuple = None,
    iou_threshold: float = None,
    iou_mode: str = 'std',
) -> Image.Image:
    """
    한 클래스 k에 대해 (normal vs event) 분포 비교 패널.
      - normal = (class=0, event=0) ∪ (class=k, event=0)  → 흰색
      - event  = (class=k, event=1)                       → CATEGORY_COLOR_MAP[k]
    히스토그램(비율 정규화) + mean / mean±std 휘스커 + IoU 통계 표기.
    """
    NORMAL_COLOR = (255, 255, 255)
    EVENT_COLOR = CATEGORY_COLOR_MAP.get(class_id, (255, 0, 0))

    img = Image.new('RGB', (max(width, 1), max(height, 1)), color=(0, 0, 0))
    if width <= 1 or height <= 1:
        return img
    drawer = ImageDraw.Draw(img)

    base_title = max(12, int(height / 22))
    base_axis = max(9, int(height / 34))
    base_stat = max(10, int(height / 30))
    try:
        font_title = ImageFont.truetype('./utils/arial.ttf', size=base_title)
        font_axis = ImageFont.truetype('./utils/arial.ttf', size=base_axis)
        font_stat = ImageFont.truetype('./utils/arial.ttf', size=base_stat)
    except Exception:
        font_title = ImageFont.load_default()
        font_axis = ImageFont.load_default()
        font_stat = ImageFont.load_default()

    title_text = f"{class_name}  (mode={iou_mode}"
    if iou_threshold is not None:
        title_text += f", thr={iou_threshold:.2f}"
    if iou_value is not None:
        title_text += f", IoU={iou_value:.3f}"
    title_text += ")"

    series = []  # (label, color, scores)
    if normal_scores is not None and len(normal_scores) > 0:
        series.append(('normal', NORMAL_COLOR, np.asarray(normal_scores)))
    if event_scores is not None and len(event_scores) > 0:
        series.append(('event ', EVENT_COLOR, np.asarray(event_scores)))

    title_h = base_title + 4
    stat_line_h = base_stat + 3
    stat_block_h = stat_line_h * 2 + 4   # 두 줄 (normal / event)
    pad_l, pad_r = 46, 14
    pad_t = title_h + stat_block_h + 4
    pad_b = base_axis + 16

    drawer.text((pad_l, 4), title_text, fill=(255, 255, 255), font=font_title)

    if len(series) == 0:
        drawer.text((pad_l, title_h + 6), f"{class_name}: no scores", fill=(200, 200, 200), font=font_stat)
        return img

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    if plot_w <= 5 or plot_h <= 5:
        return img

    flat = np.concatenate([s for _, _, s in series])
    x_min = float(flat.min())
    x_max = float(flat.max())
    if x_max - x_min < 1e-6:
        x_max = x_min + 1e-6
    rng = x_max - x_min
    x_min -= rng * 0.05
    x_max += rng * 0.05

    bin_edges = np.linspace(x_min, x_max, num_bins + 1)

    series_hist = []  # (label, color, ratios, stats)
    max_ratio = 0.0
    for label, color, scores in series:
        counts, _ = np.histogram(scores, bins=bin_edges)
        total = counts.sum()
        ratios = (counts / total) if total > 0 else counts.astype(float)
        st = {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'n': int(len(scores)),
        }
        series_hist.append((label, color, ratios, st))
        if ratios.size and ratios.max() > max_ratio:
            max_ratio = float(ratios.max())
    if max_ratio <= 0:
        max_ratio = 1.0
    y_top = max_ratio * 1.15

    # 상단 통계 텍스트 (normal / event)
    stat_y = title_h + 2
    for label, color, ratios, st in series_hist:
        text = (f"{label}: n={st['n']}  mean={st['mean']:.3f}  std={st['std']:.3f}  "
                f"min={st['min']:.3f}  max={st['max']:.3f}")
        drawer.text((pad_l, stat_y), text, fill=color, font=font_stat)
        stat_y += stat_line_h

    def x_for(v: float) -> float:
        return pad_l + (v - x_min) / (x_max - x_min) * plot_w

    def y_for(r: float) -> float:
        return pad_t + plot_h - (r / y_top) * plot_h

    axis_color = (180, 180, 180)
    plot_bottom = pad_t + plot_h
    drawer.line([(pad_l, plot_bottom), (pad_l + plot_w, plot_bottom)], fill=axis_color, width=1)
    drawer.line([(pad_l, pad_t), (pad_l, plot_bottom)], fill=axis_color, width=1)

    n_xticks = 6
    for i in range(n_xticks):
        v = x_min + (x_max - x_min) * i / (n_xticks - 1)
        x = pad_l + plot_w * i / (n_xticks - 1)
        drawer.line([(x, plot_bottom), (x, plot_bottom + 4)], fill=axis_color)
        drawer.text((x - 14, plot_bottom + 6), f"{v:.2f}", fill=axis_color, font=font_axis)

    n_yticks = 5
    for i in range(n_yticks):
        v = y_top * i / (n_yticks - 1)
        y = pad_t + plot_h - plot_h * i / (n_yticks - 1)
        drawer.line([(pad_l - 4, y), (pad_l, y)], fill=axis_color)
        drawer.text((4, y - 6), f"{v:.2f}", fill=axis_color, font=font_axis)

    drawer.text((pad_l + plot_w / 2 - 30, height - base_axis - 2), "similarity",
                fill=axis_color, font=font_axis)

    # iou_mode='hist': normal ∩ event 면적을 반투명 채움 (event 색)
    if iou_mode == 'hist' and len(series_hist) == 2:
        bin_w_fill = plot_w / num_bins
        h_normal = series_hist[0][2]
        h_event = series_hist[1][2]
        fill_alpha = int(round(255 * 0.3))
        rgba = (EVENT_COLOR[0], EVENT_COLOR[1], EVENT_COLOR[2], fill_alpha)
        overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
        overlay_drawer = ImageDraw.Draw(overlay)
        any_filled = False
        for i in range(num_bins):
            o = min(float(h_normal[i]), float(h_event[i]))
            if o <= 0:
                continue
            x0 = pad_l + i * bin_w_fill
            x1 = pad_l + (i + 1) * bin_w_fill
            y_o = y_for(o)
            overlay_drawer.rectangle([x0, y_o, x1, plot_bottom], fill=rgba)
            any_filled = True
        if any_filled:
            composite = Image.alpha_composite(img.convert('RGBA'), overlay)
            img.paste(composite.convert('RGB'))
        drawer.line([(pad_l, plot_bottom), (pad_l + plot_w, plot_bottom)], fill=axis_color, width=1)

    # 라인 히스토그램(계단형)
    bin_w = plot_w / num_bins
    for label, color, ratios, st in series_hist:
        pts = []
        for i, r in enumerate(ratios):
            x0 = pad_l + i * bin_w
            x1 = pad_l + (i + 1) * bin_w
            y = y_for(r)
            pts.append((x0, y))
            pts.append((x1, y))
        if len(pts) >= 2:
            drawer.line(pts, fill=color, width=2)

    # 평균/표준편차 오버레이
    whisker_top = pad_t + 6
    whisker_step = max(8, min(14, (plot_h * 0.18) / max(1, len(series_hist))))
    for idx, (label, color, ratios, st) in enumerate(series_hist):
        x_mean = x_for(st['mean'])
        x_lo = x_for(max(x_min, st['mean'] - st['std']))
        x_hi = x_for(min(x_max, st['mean'] + st['std']))

        # mean 점선
        y_cur = pad_t
        seg = 4
        while y_cur < plot_bottom:
            y_next = min(y_cur + seg, plot_bottom)
            drawer.line([(x_mean, y_cur), (x_mean, y_next)], fill=color, width=1)
            y_cur += seg * 2

        # mean±std 휘스커
        y_w = whisker_top + idx * whisker_step
        cap = 4
        drawer.line([(x_lo, y_w), (x_hi, y_w)], fill=color, width=2)
        drawer.line([(x_lo, y_w - cap), (x_lo, y_w + cap)], fill=color, width=1)
        drawer.line([(x_hi, y_w - cap), (x_hi, y_w + cap)], fill=color, width=1)
        r = 3
        drawer.ellipse([x_mean - r, y_w - r, x_mean + r, y_w + r], fill=color, outline=color)

    # std-bar 겹침 띠 (event 색)
    if overlap_std is not None:
        lo, hi = overlap_std
        x_lo = x_for(max(x_min, lo))
        x_hi = x_for(min(x_max, hi))
        if x_hi > x_lo:
            strip_h = max(3, int(plot_h * 0.025))
            y_strip_top = plot_bottom - 2 - strip_h
            y_strip_bot = y_strip_top + strip_h
            drawer.rectangle([x_lo, y_strip_top, x_hi, y_strip_bot],
                             fill=EVENT_COLOR, outline=EVENT_COLOR)

    return img


def main(
    video_path,
    text_json_path,
    model_path,
    class_dict,
    queue_size,
    alarm_duration_threshold,
    model_input_fps,
    save_speed,
    output_path,
    split,
    save_video,
    display,
    classes,
    iou_threshold,
    iou_mode,
    iou_hist_bins,
):
    setup_model_and_engine()

    model = TRTInference(model_path)
    image_size = 336
    print('CLIP configs:', pe.CLIP.available_configs())

    # === text_features JSON 직접 로드 (event 컬럼 사용) ===
    # 새 포맷: {class, event, prompt, ID, feature}
    #   class=0          → general normal (각 클래스 normal 풀에 항상 합쳐짐)
    #   class=k>0,event=0 → 클래스 k의 normal 프롬프트
    #   class=k>0,event=1 → 클래스 k의 event 프롬프트
    with open(text_json_path, 'r', encoding='utf-8') as f:
        items = json.load(f)

    # 어떤 비-zero 클래스를 추론 대상으로 삼을지 결정 (--classes 우선)
    if classes is None:
        target_event_classes = [c for c in class_dict.keys() if c != NORMAL_CATEGORY_ID]
    else:
        target_event_classes = [int(c) for c in classes if int(c) != NORMAL_CATEGORY_ID]

    # JSON 자체에 존재하는 클래스에 한정
    json_classes = set(int(it['class']) for it in items)
    target_event_classes = [c for c in target_event_classes if c in json_classes]

    # normal 풀에 항상 class 0 을 포함
    keep_classes = set([NORMAL_CATEGORY_ID]) | set(target_event_classes)
    items = [it for it in items if int(it['class']) in keep_classes]

    class_list_np = np.array([int(it['class']) for it in items])
    event_list_np = np.array([int(it.get('event', 0)) for it in items])
    text_features = torch.tensor([it['feature'] for it in items], dtype=torch.float32).cuda()

    categories = list(class_dict.keys())

    print('class_dict keys:', list(class_dict.keys()))
    print('event target classes:', target_event_classes)
    print('JSON entries used   :', len(items))
    for k in [NORMAL_CATEGORY_ID] + target_event_classes:
        n_norm = int(((class_list_np == k) & (event_list_np == 0)).sum())
        n_evt = int(((class_list_np == k) & (event_list_np == 1)).sum())
        print(f'  class={k}({class_dict.get(k, "?")}): normal={n_norm}, event={n_evt}')

    os.makedirs(output_path, exist_ok=True)
    os.makedirs(os.path.join(output_path, 'inference'), exist_ok=True)
    pred_path = os.path.join(output_path, 'pred')
    os.makedirs(pred_path, exist_ok=True)

    video_files = utils.get_video_files(video_path)
    if split is not None:
        total_files = len(video_files)
        chunk_size = math.ceil(total_files / split[0])
        start_idx = (split[1] - 1) * chunk_size
        end_idx = min(split[1] * chunk_size, total_files)
        video_files = video_files[start_idx:end_idx]

    for video_file in video_files:
        event_manager = PEEventStateManager(categories, queue_size=queue_size, threshold=alarm_duration_threshold)

        file_name = os.path.splitext(os.path.basename(video_file))[0]
        output_dict = defaultdict(list)   # 프레임별 알람 0/1 로그 (CSV 저장용)
        ratio_dict = defaultdict(list)
        preprocess_time = []
        inference_time = []
        total_time = []

        vid = cv2.VideoCapture(video_file)
        orig_fps = vid.get(cv2.CAP_PROP_FPS)
        max_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
        if orig_fps <= 0:
            continue
        duration_sec = max_frames / orig_fps

        count = max(1, model_input_fps * int(max_frames / orig_fps))
        if count <= 0:
            print(f"Skipping {video_file}: sampled frame count is 0")
            vid.release()
            continue
        frame_indices = np.floor(np.arange(count) * max_frames / count).astype(int)
        print(frame_indices)

        # 출력 fps = model_input_fps * save_speed
        # (save_speed=1 → 원본과 동일 시간 흐름, save_speed=N → N배속 재생)
        video_maker = utils.VideoFromPIL(
            output_path=os.path.join(output_path, 'inference', f"{file_name}.mp4"),
            model_input_fps=model_input_fps,
            save_speed=save_speed,
        )
        to_pil_image = torchvision.transforms.ToPILImage()

        frame_idx = -1
        while True:
            frame_idx += 1
            ret, frame = vid.read()
            if not ret:
                break
            if frame_idx in frame_indices:
                t0 = time.time()

                roi_polygon = []
                roi_np = np.array(roi_polygon, dtype=np.float32) if len(roi_polygon) > 0 else None

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                frame_t = torch.from_numpy(img_rgb).to("cuda")
                if roi_np is not None and roi_np.size > 0:
                    crop_chw = torch_crop_region(frame_t, roi_np, pad_color=(114, 114, 114))
                else:
                    crop_chw = frame_t.permute(2, 0, 1).contiguous()

                image_cuda = preprocess_image([crop_chw], size=image_size, device="cuda")

                with torch.inference_mode():
                    visual_vec = model(image_cuda)
                    features = visual_vec / visual_vec.norm(dim=-1)
                t1 = time.time()

                # 현재 프레임 시각 피처 vs 전체 텍스트 프롬프트 코사인 유사도
                scores = (features @ text_features.T)[0]
                scores_np = scores.detach().cpu().numpy()

                # === 클래스별 (normal vs event) 분포 ===
                # 각 비-zero 클래스 k에 대해:
                #   normal_k = (class==0, event==0) ∪ (class==k, event==0)
                #   event_k  = (class==k, event==1)
                general_normal_mask = (class_list_np == NORMAL_CATEGORY_ID) & (event_list_np == 0)

                per_class_dists = {}     # k -> {'normal': arr, 'event': arr}
                per_class_stats = {}     # k -> {'normal': stat_dict, 'event': stat_dict}
                ious_per_cat = {}
                overlaps_per_cat = {}

                for k in target_event_classes:
                    normal_mask = general_normal_mask | (
                        (class_list_np == k) & (event_list_np == 0)
                    )
                    event_mask = (class_list_np == k) & (event_list_np == 1)
                    n_scores = scores_np[normal_mask]
                    e_scores = scores_np[event_mask]
                    per_class_dists[k] = {'normal': n_scores, 'event': e_scores}

                    if len(n_scores) == 0 or len(e_scores) == 0:
                        continue

                    n_st = {
                        'mean': float(np.mean(n_scores)),
                        'std':  float(np.std(n_scores)),
                        'min':  float(np.min(n_scores)),
                        'max':  float(np.max(n_scores)),
                        'n':    int(len(n_scores)),
                    }
                    e_st = {
                        'mean': float(np.mean(e_scores)),
                        'std':  float(np.std(e_scores)),
                        'min':  float(np.min(e_scores)),
                        'max':  float(np.max(e_scores)),
                        'n':    int(len(e_scores)),
                    }
                    per_class_stats[k] = {'normal': n_st, 'event': e_st}

                    # std-bar 겹침 구간 (시각화 + std 모드 IoU)
                    lo = max(n_st['mean'] - n_st['std'], e_st['mean'] - e_st['std'])
                    hi = min(n_st['mean'] + n_st['std'], e_st['mean'] + e_st['std'])
                    if hi > lo:
                        overlaps_per_cat[k] = (lo, hi)

                    if iou_mode == 'std':
                        iou_val = compute_std_iou(
                            n_st['mean'], n_st['std'], e_st['mean'], e_st['std']
                        )
                    else:  # 'hist'  — 같은 클래스의 normal/event 분포에 대한 면적 IoU
                        lo_all = float(min(n_scores.min(), e_scores.min()))
                        hi_all = float(max(n_scores.max(), e_scores.max()))
                        if hi_all - lo_all < 1e-6:
                            hi_all = lo_all + 1e-6
                        edges = np.linspace(lo_all, hi_all, int(iou_hist_bins) + 1)
                        h_n, _ = np.histogram(n_scores, bins=edges)
                        h_e, _ = np.histogram(e_scores, bins=edges)
                        h_n = (h_n / h_n.sum()) if h_n.sum() > 0 else h_n.astype(float)
                        h_e = (h_e / h_e.sum()) if h_e.sum() > 0 else h_e.astype(float)
                        iou_val = compute_hist_iou(h_n, h_e)
                    ious_per_cat[k] = float(iou_val)

                # 알림 발생: 동일 클래스 내 normal vs event IoU < threshold 인 클래스만 후보
                predicts = [k for k, iv in ious_per_cat.items() if iv < iou_threshold]
                alarms = event_manager.update(predicts)
                dq_state = {cat: sum(dq) for cat, dq in event_manager.duration_queue.items()}

                t2 = time.time()

                # 프레임별 알람 로그 누적 (normal=0 은 항상 0으로 기록)
                output_dict['frame'].append(int(frame_idx))
                for cls_num, cls_name in class_dict.items():
                    output_dict[cls_name].append(1 if cls_num in alarms and cls_num != NORMAL_CATEGORY_ID else 0)

                preprocess_time.append(t1 - t0)
                inference_time.append(t2 - t1)
                total_time.append(t2 - t0)

                if save_video:
                    crop_hwc = crop_chw.permute(1, 2, 0).contiguous().cpu().numpy()
                    tensor = torch.from_numpy(crop_hwc).permute(2, 0, 1).contiguous()
                    pil_img = to_pil_image(tensor)

                    # 알림 UI: 기존 utils.draw의 빨간 테두리 + ALARM 텍스트만 사용
                    pil_img = utils.draw(
                        pil_img,
                        prompt_list=np.array([]),
                        class_list=np.array([]),
                        text_probs=torch.zeros(0),
                        predicts=predicts,
                        alarms=alarms,
                        dq_state=dq_state,
                        queue_size=queue_size,
                        output_path=None,
                        show_prompt=False,
                        class_dict=class_dict,
                    )

                    if display:
                        # 비-zero 클래스마다 1개씩 (normal vs event) 패널을 그려 가로로 이어붙임
                        panel_h = max(240, pil_img.height // 3)
                        ordered_classes = [k for k in target_event_classes if k in per_class_dists]
                        n_panels = max(1, len(ordered_classes))
                        panel_w = pil_img.width // n_panels
                        row = Image.new('RGB', (pil_img.width, panel_h), color=(0, 0, 0))
                        x_off = 0
                        for idx, k in enumerate(ordered_classes):
                            # 마지막 패널이 정수 나눗셈 잉여 픽셀까지 채우도록 너비 보정
                            w_this = panel_w if idx < n_panels - 1 else (pil_img.width - x_off)
                            d = per_class_dists[k]
                            panel = render_class_normal_event_panel(
                                class_id=k,
                                class_name=class_dict.get(k, str(k)),
                                normal_scores=d['normal'],
                                event_scores=d['event'],
                                width=w_this,
                                height=panel_h,
                                num_bins=iou_hist_bins,
                                iou_value=ious_per_cat.get(k),
                                overlap_std=overlaps_per_cat.get(k),
                                iou_threshold=iou_threshold,
                                iou_mode=iou_mode,
                            )
                            row.paste(panel, (x_off, 0))
                            x_off += w_this
                        out_img = utils.stack_vertical(pil_img, row)
                    else:
                        out_img = pil_img
                    video_maker.add_frame(out_img)

                # 콘솔 로그: 프레임별 클래스별 normal/event 분포 통계 + IoU
                print("==============================")
                print(f"File                : {video_file}")
                print(f"Split               : split_size={split[0]} split_k={split[1]}")
                print(f"Frame               : {frame_idx}/{max_frames}")
                print(f"Number of prompts   : {len(text_features)}")
                print(f"Pre-processing time : {preprocess_time[-1]:.3f} sec")
                print(f"Inference time      : {inference_time[-1]:.3f} sec")
                print(f"Total time          : {total_time[-1]:.3f} sec")
                for k in target_event_classes:
                    label = class_dict.get(k, str(k))
                    if k not in per_class_stats:
                        d = per_class_dists.get(k, {})
                        n_n = len(d.get('normal', []))
                        n_e = len(d.get('event', []))
                        print(f"  {label:>10s}: normal n={n_n}  event n={n_e}  (insufficient for IoU)")
                        continue
                    s = per_class_stats[k]
                    iou_val = ious_per_cat.get(k, 0.0)
                    print(f"  {label:>10s}: "
                          f"normal[n={s['normal']['n']} mean={s['normal']['mean']:.3f} std={s['normal']['std']:.3f}]  "
                          f"event[n={s['event']['n']} mean={s['event']['mean']:.3f} std={s['event']['std']:.3f}]  "
                          f"IoU={iou_val:.3f}")
                print(f"IoU mode={iou_mode}  threshold={iou_threshold}  predicts={sorted(predicts)}  alarms={sorted(alarms)}")
                print("==============================")

        if save_video:
            video_maker.save()
        vid.release()

        # 추론 프레임 이외 구간 누락 프레임 양방향 fill 후 CSV / config 저장
        for key, vals in output_dict.items():
            if key == 'frame':
                continue
            ratio_dict[key] = float(np.mean(vals)) if len(vals) > 0 else 0.0

        if len(output_dict.get('frame', [])) > 0:
            output_dict = utils.interpolate_missing_frames(output_dict, orig_fps, max_frames)
            perf = {
                'video_length': duration_sec,
                'max_frames': max_frames,
                'Preprocess time (avg)': statistics.mean(preprocess_time) if preprocess_time else 0.0,
                'Inference time (avg)': statistics.mean(inference_time) if inference_time else 0.0,
                'Pre + Inf time (avg)': statistics.mean(total_time) if total_time else 0.0,
                'Predict class ratio': ratio_dict,
            }
            config = {
                'model': {'name': 'Perception Encoder'},
                'path': {
                    'video_path': video_path,
                    'csv_save_path': pred_path,
                    'config_save_path': pred_path,
                    'video_file': video_file,
                },
                'alarm': {
                    'iou_mode': iou_mode,
                    'iou_threshold': iou_threshold,
                    'iou_hist_bins': iou_hist_bins,
                    'queue_size': queue_size,
                    'alarm_duration_threshold': alarm_duration_threshold,
                    'model_input_fps': model_input_fps,
                    'save_speed': save_speed,
                },
                'performance': perf,
                'dummy': {'split': split},
            }
            utils.save_config(config, os.path.join(pred_path, file_name))
            utils.save_model_output(output_dict, os.path.join(pred_path, file_name))


def str2list(v):
    return v.split(",")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-v', '--video_path', required=True)
    parser.add_argument('-o', '--output_path', default='./results', required=True)
    parser.add_argument('-q', '--queue_size', type=int, default=4)
    parser.add_argument('-m', '--model_path', type=str, default="./model/PE-Core-L14-336.engine")

    parser.add_argument('-a', '--alarm_duration_threshold', type=int, default=2)
    parser.add_argument('-i', '--model_input_fps', type=int, default=2)
    parser.add_argument('-ss', '--save_speed', type=float, default=1,
                        help='저장 영상 재생 속도 배율. save_speed=1이면 원본과 동일한 시간 흐름, '
                             'save_speed=N이면 N배속으로 저장 (output fps = model_input_fps * save_speed)')
    parser.add_argument('-t', '--text_json_path', type=str, default='./data/text_features.json')

    parser.add_argument('-c', '--category', required=True)
    parser.add_argument('-d', '--detail', default='', nargs='?')
    parser.add_argument('-s', '--save_video', action='store_true')
    parser.add_argument('--display', action='store_true',
                        help='지정 시 영상 아래에 카테고리별 유사도 히스토그램 패널을 함께 그린다. '
                             '미지정 시 알림 UI(빨간 테두리 + ALARM 텍스트)만 그린다.')
    parser.add_argument("--classes", type=str2list, default=None, help="숫자 리스트 입력")
    parser.add_argument('--split_size', type=int, default=1)
    parser.add_argument('--split_k', type=int, default=1)

    # IoU 기반 알림 옵션
    parser.add_argument('--iou_threshold', type=float, default=0.1,
                        help='IoU < threshold 일 때 이벤트 후보로 간주하여 알림 카운트 증가 (default: 0.1)')
    parser.add_argument('--iou_mode', type=str, default='std', choices=['std', 'hist'],
                        help="IoU 계산 방식: 'std'=평균±표준편차 구간 IoU, 'hist'=히스토그램 면적 IoU (default: std)")
    parser.add_argument('--iou_hist_bins', type=int, default=80,
                        help="iou_mode='hist' 일 때 IoU 계산용 히스토그램 bin 수 (default: 80)")

    args = parser.parse_args()
    class_dict = {0: 'normal', 1: 'falldown', 2: 'fire', 3: 'smoke', 4: 'smoking'}
    main(
        video_path=args.video_path,
        text_json_path=args.text_json_path,
        model_path=args.model_path,
        class_dict=class_dict,
        queue_size=args.queue_size,
        alarm_duration_threshold=args.alarm_duration_threshold,
        model_input_fps=args.model_input_fps,
        save_speed=args.save_speed,
        output_path=os.path.join(args.output_path, f"{args.category}_{args.detail}"),
        split=(args.split_size, args.split_k),
        save_video=args.save_video,
        display=args.display,
        classes=args.classes,
        iou_threshold=args.iou_threshold,
        iou_mode=args.iou_mode,
        iou_hist_bins=args.iou_hist_bins,
    )
