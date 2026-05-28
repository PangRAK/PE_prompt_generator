import time
import statistics
import os
import sys
import json
import glob
from typing import Tuple
from collections import defaultdict, deque

import torch
import torchvision
import cv2
import numpy as np
import argparse
import math

import utils.utils as utils
import core.vision_encoder.pe as pe
from utils.trt_load import TRTInference
from utils.trt_utils import preprocess_image
from download.model_setup import setup_model_and_engine

def _to_chw(frame: torch.Tensor) -> torch.Tensor:
    """
    (H,W,C) 또는 (C,H,W) 텐서를 (C,H,W)로 강제 변환.

    반환: (C,H,W) 형태의 연속 텐서
    """
    if frame.ndim != 3:
        raise ValueError("frame must be 3D.")
    if frame.shape[0] in (1, 3, 4):   # (C,H,W)
        return frame.contiguous()
    if frame.shape[-1] in (1, 3, 4):  # (H,W,C) -> (C,H,W)
        return frame.permute(2, 0, 1).contiguous()
    raise ValueError("frame must be (C,H,W) or (H,W,C).")

def torch_crop_region(frame: torch.Tensor, poly_np: np.array, pad_color: Tuple[int] = (114, 114, 114)) -> torch.Tensor:
    """
    ROI의 bounding box로 잘라낸 뒤,
    잘라낸 crop 내부에서 ROI 바깥(~mask)을 pad_color로 채움.
    
    반환: (C,h,w) torch.Tensor (입력 dtype/디바이스 유지)
    """
    chw = _to_chw(frame)
    C, H, W = chw.shape
    device, dtype = chw.device, chw.dtype

    # polygon
    poly = np.asarray(poly_np, dtype=np.float32)
    if poly.ndim != 2 or poly.shape[1] != 2:
        raise ValueError("region polygon must have shape (N,2)")

    x_min = int(np.floor(max(0, poly[:, 0].min())))
    y_min = int(np.floor(max(0, poly[:, 1].min())))
    x_max = int(np.ceil(min(float(W - 1), poly[:, 0].max())))
    y_max = int(np.ceil(min(float(H - 1), poly[:, 1].max())))
    if x_max < x_min or y_max < y_min:
        # 비정상 ROI -> 원본 반환
        return chw

    # crop 복제
    crop = chw[:, y_min:y_max + 1, x_min:x_max + 1].clone()   # (C,h,w)
    h, w = crop.shape[1], crop.shape[2]

    # bbox 좌표계 polygon (torch)
    poly_x = torch.as_tensor(poly[:, 0] - x_min, device=device, dtype=torch.float32)
    poly_y = torch.as_tensor(poly[:, 1] - y_min, device=device, dtype=torch.float32)
    n = poly_x.numel()

    # grid
    xs = torch.arange(w, device=device, dtype=torch.float32)
    ys = torch.arange(h, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing='xy')
    px = grid_x.reshape(-1)
    py = grid_y.reshape(-1)

    # ray casting (even-odd)
    inside = torch.zeros_like(px, dtype=torch.bool)
    xj, yj = poly_x[-1], poly_y[-1]
    eps = 1e-12
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi + eps) + xi)
        inside ^= cond
        xj, yj = xi, yi
    mask = inside.reshape(h, w)  # True = ROI 내부

    # ROI 바깥(~mask)을 pad_color로 채움
    bg = torch.tensor(pad_color, device=device, dtype=dtype)
    if C == 1:
        crop[0][~mask] = bg[0]
    else:
        for c in range(min(C, 3)):
            crop[c][~mask] = bg[c]

    return crop

class PEEventStateManager:
    def __init__(self, categories, queue_size=4, threshold=2):
        self.queue_size = queue_size
        self.threshold = threshold
        # duration_queue per category_id
        self.duration_queue = {cat: deque([0]*queue_size, maxlen=self.queue_size) for cat in categories}

    def update(self, predicts):
        alarms = []
        for cat, dq in self.duration_queue.items():
            # 카테고리별 큐 생성
            dq.append(1 if cat in predicts and cat != 0 else 0)
            if sum(dq) >= self.threshold:
                alarms.append(cat)
        return alarms

def resolve_category_ids(class_list, categories):
    """
    텍스트 features에 존재하는 카테고리만 입력 순서를 유지해 반환.
    """
    class_arr = np.asarray(class_list)
    available = {int(c) for c in np.unique(class_arr)}
    category_ids = []
    missing_categories = []
    for category in categories:
        if int(category) in available:
            category_ids.append(int(category))
        else:
            missing_categories.append(int(category))

    if missing_categories:
        print(f"Warning: no text features found for categories, skipping: {missing_categories}")

    if not category_ids:
        raise ValueError("No text features found for the requested categories.")

    return np.array(category_ids)


def compute_category_scores_with_trimmed_mean(similarities, category_masks, trim_pct=0.025):
    """
    프롬프트 단위 유사도에서 카테고리별 상하위 trim_pct를 outlier로 제거한 뒤
    평균을 내어 카테고리 점수를 반환.
    """
    scores = []
    for mask in category_masks:
        cat_sims = similarities[mask]
        n = cat_sims.numel()
        sorted_sims, _ = torch.sort(cat_sims)
        k = int(math.floor(n * trim_pct))
        if 2 * k >= n:
            trimmed = sorted_sims
        elif k > 0:
            trimmed = sorted_sims[k:n - k]
        else:
            trimmed = sorted_sims
        scores.append(trimmed.mean())
    return torch.stack(scores, dim=0)


def load_id_folder_matching(json_path):
    """
    {id: 샘플 이미지 폴더 경로} 매칭 JSON 로드. id는 int로 변환.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items() if v}


def encode_folder_images(folder, model, image_size,
                        exts=('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
    """
    폴더 내 모든 이미지를 visual feature로 인코딩(단위 정규화).

    Returns:
        torch.Tensor: (N_imgs, D) 또는 None (이미지가 없을 경우)
    """
    image_paths = []
    for ext in exts:
        image_paths.extend(glob.glob(os.path.join(folder, f'*{ext}')))
        image_paths.extend(glob.glob(os.path.join(folder, f'*{ext.upper()}')))
    image_paths = sorted(set(image_paths))
    if not image_paths:
        return None

    feats = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Warning: failed to read {path}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        chw = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous().to("cuda")
        image_cuda = preprocess_image([chw], size=image_size, device="cuda")
        with torch.inference_mode():
            visual_vec = model(image_cuda)
            feat = visual_vec / visual_vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        feats.append(feat.reshape(-1))

    if not feats:
        return None
    return torch.stack(feats, dim=0)


def compute_folder_category_scores(text_features, category_masks, id_folder_map,
                                   target_folder_ids, model, image_size, trim_pct=0.025):
    """
    각 폴더의 샘플 이미지 -> 프롬프트 유사도 -> 카테고리별 trimmed mean -> 이미지 평균
    -> 폴더별 (이벤트) 카테고리 유사도(C,) 반환.

    target_folder_ids 에는 normal 폴더와 이벤트 폴더가 모두 포함될 수 있으며,
    text_features 는 이벤트 프롬프트만 들고 있어도 무방함.

    Returns:
        dict {folder_id: tensor (n_categories,)}
    """
    folder_cat_scores = {}
    for folder_id in target_folder_ids:
        if folder_id not in id_folder_map:
            print(f"Warning: id={folder_id} missing in id_folder_matching, skip calibration")
            continue
        folder = id_folder_map[folder_id]
        feats = encode_folder_images(folder, model, image_size)
        if feats is None:
            print(f"Warning: no images found in {folder}")
            continue

        all_prompt_scores = feats @ text_features.T  # (N_imgs, N_prompts)
        per_img_cat_scores = []
        for i in range(all_prompt_scores.shape[0]):
            cat_scores = compute_category_scores_with_trimmed_mean(
                all_prompt_scores[i], category_masks, trim_pct=trim_pct
            )
            per_img_cat_scores.append(cat_scores)
        per_img_cat_scores = torch.stack(per_img_cat_scores, dim=0)  # (N_imgs, C)
        folder_cat_scores[int(folder_id)] = per_img_cat_scores.mean(dim=0)
    return folder_cat_scores


def build_event_calibration(category_ids, folder_cat_scores, normal_id=0):
    """
    normal 프롬프트를 베이스라인으로 차분한 형태로 캘리브레이션:
      normal_ref[idx_c] = sim(c prompts, normal folder) - sim(normal prompts, normal folder)  -> 0
      event_ref [idx_c] = sim(c prompts, c folder)      - sim(normal prompts, c folder)        -> 1

    normal_id 위치는 NaN으로 두어 사용처에서 마스킹 가능.
    """
    cats = category_ids.tolist()
    if normal_id not in folder_cat_scores:
        raise ValueError(f"Normal folder (id={normal_id}) is missing in folder scores.")
    if normal_id not in cats:
        raise ValueError(f"Normal category (id={normal_id}) is missing in category_ids.")
    normal_idx = cats.index(normal_id)

    fc_norm = folder_cat_scores[normal_id]                # (n,) sim(each-cat prompts, normal folder)
    norm_baseline_at_norm = fc_norm[normal_idx]           # scalar: sim(normal prompts, normal folder)

    n = len(cats)
    normal_ref = torch.full((n,), float('nan'), device=fc_norm.device, dtype=fc_norm.dtype)
    event_ref = torch.full((n,), float('nan'), device=fc_norm.device, dtype=fc_norm.dtype)

    for ci, cat in enumerate(cats):
        if cat == normal_id:
            continue
        if cat not in folder_cat_scores:
            print(f"Warning: no folder for category {cat}; cannot calibrate.")
            continue
        fc_evt = folder_cat_scores[cat]                   # (n,) sim(each-cat prompts, c folder)
        normal_ref[ci] = fc_norm[ci] - norm_baseline_at_norm
        event_ref[ci] = fc_evt[ci] - fc_evt[normal_idx]
    return normal_ref, event_ref


def validate_calibration(category_ids, normal_ref, event_ref, normal_id=0):
    """
    각 이벤트 카테고리에 대해 event_ref > normal_ref 인지 검증.
    하나라도 위반이면 메시지를 출력하고 sys.exit(1).
    """
    cats = category_ids.tolist()
    bad = []
    for ci, cat in enumerate(cats):
        if cat == normal_id:
            continue
        if bool(torch.isnan(event_ref[ci])):
            continue
        n_val = float(normal_ref[ci].item())
        e_val = float(event_ref[ci].item())
        if e_val <= n_val:
            bad.append((cat, n_val, e_val))
    if bad:
        msg_lines = [
            "=" * 60,
            "ERROR: 캘리브레이션이 잘못되었습니다 (event_ref <= normal_ref).",
            "이벤트 폴더 이미지가 normal 폴더 이미지보다 해당 카테고리 프롬프트와",
            "덜 비슷하게 측정되어 [0, 1] 스케일링이 불가합니다.",
            "프롬프트 또는 샘플 이미지를 점검해 주세요.",
        ]
        for cat, n_val, e_val in bad:
            msg_lines.append(f"  - category {cat}: normal_ref={n_val:.6f}, event_ref={e_val:.6f}")
        msg_lines.append("=" * 60)
        print("\n".join(msg_lines), file=sys.stderr)
        sys.exit(1)


def select_event_indices(category_ids, normal_ref, event_ref, normal_id=0):
    """
    스케일링이 가능한 이벤트 카테고리(=normal이 아니고 event_ref 가 NaN이 아닌)의
    인덱스/ id 리스트 반환.
    """
    cats = category_ids.tolist()
    indices = [
        i for i, c in enumerate(cats)
        if c != normal_id and not bool(torch.isnan(event_ref[i]))
    ]
    ids = [cats[i] for i in indices]
    return indices, ids


def scale_event_scores(category_scores, event_indices, normal_ref, event_ref, eps=1e-6):
    """
    이벤트 카테고리 raw 점수를 normal/event 기준으로 [0, 1] 선형 매핑.
    """
    if not event_indices:
        return torch.zeros(0, device=category_scores.device)
    idx = torch.tensor(event_indices, device=category_scores.device)
    raw = category_scores[idx]
    n_ref = normal_ref[idx]
    e_ref = event_ref[idx]
    denom = (e_ref - n_ref).clamp_min(eps)
    return (raw - n_ref) / denom

def main(
        video_path,
        text_json_path,
        model_path,
        class_dict,
        window_size,
        interval,
        stride,
        queue_size, alarm_duration_threshold, model_input_fps, save_speed,
        output_path,
        split,
        show_video,
        classes,
        args
    ):

    # 모델 없다면 onnx모델 다운로드 & trt변환
    setup_model_and_engine()

    # pytorch
    model = TRTInference(model_path)
    image_size = 336
    print('CLIP configs:', pe.CLIP.available_configs())
    
    NORMAL_ID = 0

    # id_folder_matching 로드 (normal 폴더 + 이벤트 폴더)
    id_folder_map = load_id_folder_matching(args.id_folder_matching)
    if NORMAL_ID not in id_folder_map:
        raise ValueError(f"id_folder_matching must contain normal folder (id={NORMAL_ID}).")
    event_folder_ids = sorted(c for c in id_folder_map.keys() if c != NORMAL_ID)
    if not event_folder_ids:
        raise ValueError("id_folder_matching has no event folders.")

    # 사용할 이벤트 카테고리 결정 (normal 은 별도로 항상 포함)
    if classes is None:
        target_event_classes = event_folder_ids
    else:
        user_cats = [int(c) for c in classes if int(c) != NORMAL_ID]
        target_event_classes = [c for c in user_cats if c in event_folder_ids]
    if not target_event_classes:
        raise ValueError("No overlap between --classes and event ids in id_folder_matching.")

    # normal 프롬프트도 함께 로드 (차분 베이스라인으로 사용)
    target_classes = [NORMAL_ID] + list(target_event_classes)
    _, class_list, _, text_features = utils.load_text_feature(text_json_path, target_classes)
    unique_cats = {int(c) for c in np.unique(class_list)}
    if NORMAL_ID not in unique_cats:
        raise ValueError(
            f"Normal category (id={NORMAL_ID}) prompts must exist in {text_json_path}."
        )
    event_categories = sorted(c for c in unique_cats if c in event_folder_ids)
    all_categories = [NORMAL_ID] + event_categories

    text_features = text_features.cuda()
    # 프롬프트별 코사인 유사도 계산을 위해 단위 정규화
    text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    category_ids = resolve_category_ids(class_list, all_categories)
    category_labels = np.array([class_dict.get(cat, str(cat)) for cat in category_ids])

    class_tensor = torch.as_tensor(class_list, device=text_features.device)
    category_masks = [class_tensor == int(cat) for cat in category_ids]
    normal_idx = list(category_ids).index(NORMAL_ID)

    # 캘리브레이션: 0번(normal) 폴더 + 각 이벤트 폴더로 카테고리별 기준 유사도 산출
    calib_folder_ids = list(category_ids.tolist())
    folder_cat_scores = compute_folder_category_scores(
        text_features, category_masks, id_folder_map, calib_folder_ids,
        model, image_size, trim_pct=0.025,
    )
    normal_ref, event_ref = build_event_calibration(
        category_ids, folder_cat_scores, normal_id=NORMAL_ID
    )
    validate_calibration(category_ids, normal_ref, event_ref, normal_id=NORMAL_ID)
    event_indices, event_ids = select_event_indices(
        category_ids, normal_ref, event_ref, normal_id=NORMAL_ID
    )
    event_labels = np.array([class_dict.get(c, str(c)) for c in event_ids])

    print(list(class_dict.keys()))
    print(category_ids.tolist())
    print(f"normal_ref: {normal_ref.tolist()}")
    print(f"event_ref:  {event_ref.tolist()}")
    print(f"event_ids:  {event_ids}")

    os.makedirs(output_path, exist_ok=True)
    pred_path = os.path.join(output_path, 'inference')
    os.makedirs(pred_path, exist_ok=True)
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
        event_manager = PEEventStateManager(category_ids.tolist(), queue_size=queue_size, threshold=alarm_duration_threshold)
        score_buffer = []

        file_name = os.path.splitext(os.path.basename(video_file))[0]
        output_dict = defaultdict(list)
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
            print(f"Skipping {video_file}: sampled frame count is 0 (max_frames={max_frames}, orig_fps={orig_fps})")
            vid.release()
            continue
        # Divide the full frame range into `count` equal bins and use the first frame of each bin.
        frame_indices = np.floor(np.arange(count) * max_frames / count).astype(int)
        print(frame_indices)

        video_maker = utils.VideoFromPIL(
            output_path=os.path.join(output_path, 'inference', f"{file_name}.mp4"),
            model_input_fps=model_input_fps,
            save_speed=save_speed,
            output_fps=orig_fps,
            preserve_source_timing=False,
            total_source_frames=max_frames,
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

                # ROI polygon 준비
                roi_polygon = [] # 일단 None
                roi_np = np.array(roi_polygon, dtype=np.float32) if len(roi_polygon) > 0 else None

                # BGR->RGB
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      

                # ROI 적용 (torch 경로로 crop/mask)
                frame_t = torch.from_numpy(img_rgb).to("cuda")
                if roi_np is not None and roi_np.size > 0:
                    crop_chw = torch_crop_region(frame_t, roi_np, pad_color=(114,114,114))
                else:
                    crop_chw = frame_t.permute(2, 0, 1).contiguous()

                image_cuda = preprocess_image([crop_chw], size=image_size, device="cuda")

                with torch.inference_mode():
                    visual_vec = model(image_cuda)
                    features = visual_vec / visual_vec.norm(dim=-1)
                t1 = time.time()

                # inference
                idxs = utils.sliding_window_indices(len(features), window_size, interval, stride)
                windows = [features[i] for i in idxs]
                avr = torch.stack([w.mean(dim=0) for w in windows])
                # 모든 프롬프트와의 유사도 -> 카테고리별 trimmed mean -> normal 베이스라인 차분 -> [0,1] 스케일링
                prompt_scores = (avr @ text_features.T)[0]
                category_scores = compute_category_scores_with_trimmed_mean(
                    prompt_scores, category_masks, trim_pct=0.025
                )
                # 차분 스코어: 이벤트 c 점수 - normal 점수 (현재 프레임에 대해)
                diff_scores = category_scores - category_scores[normal_idx]
                scaled_event_scores = scale_event_scores(
                    diff_scores, event_indices, normal_ref, event_ref
                )
                # 임계 게이트: 모든 이벤트가 임계 미만이면 normal(=0)로 예측 -> 알람 없음
                predict_idx = torch.argmax(scaled_event_scores).item()
                max_scaled = float(scaled_event_scores[predict_idx].item())
                if max_scaled < args.event_threshold:
                    predicts = np.array([NORMAL_ID])
                else:
                    predicts = np.array([event_ids[predict_idx]])

                # 쓰레시홀드 알람
                alarms = event_manager.update(predicts)
                dq_state = {cat: sum(dq) for cat, dq in event_manager.duration_queue.items()}
                t2 = time.time()

                output_dict['frame'].append(int(frame_idx))
                for cls_num, cls_name in class_dict.items():
                    output_dict[cls_name].append(1 if cls_num in alarms and cls_num != 0 else 0)
                preprocess_time.append(t1 - t0)
                inference_time.append(t2 - t1)
                total_time.append(t2 - t0)

                if show_video:
                    crop_hwc = crop_chw.permute(1, 2, 0).contiguous().cpu().numpy()
                    tensor = torch.from_numpy(crop_hwc).permute(2, 0, 1).contiguous()
                    pil_img = to_pil_image(tensor)
                    dq_state = {cat: sum(dq) for cat, dq in event_manager.duration_queue.items()}
                    out_img = utils.draw(
                        pil_img,
                        event_labels,
                        np.array(event_ids),
                        scaled_event_scores,
                        predicts,
                        alarms,
                        dq_state=dq_state,
                        queue_size=queue_size,
                        output_path=(output_path, f"{file_name}.mp4"),
                        show_prompt=args.prompt,
                        class_dict=class_dict,
                    )

                    # 시계열 그래프용 버퍼 갱신 (원본 영상속도 기준 10초 윈도우)
                    # 굵기5 라인은 텍스트 표시값과 동일한 scaled_event_scores 를 사용 (threshold와 같은 스케일)
                    score_buffer.append((
                        frame_idx,
                        {
                            'normal_sim': float(category_scores[normal_idx].item()),
                            'event_sims': {
                                int(eid): float(category_scores[eidx].item())
                                for eid, eidx in zip(event_ids, event_indices)
                            },
                            'event_scores': {
                                int(eid): float(scaled_event_scores[i].item())
                                for i, eid in enumerate(event_ids)
                            },
                        },
                    ))
                    cutoff = frame_idx - 10 * orig_fps
                    while score_buffer and score_buffer[0][0] < cutoff:
                        score_buffer.pop(0)

                    graph_h = max(80, out_img.height // 3)
                    graph_img = utils.render_score_graph(
                        score_buffer,
                        current_frame_idx=frame_idx,
                        orig_fps=orig_fps,
                        width=out_img.width,
                        height=graph_h,
                        event_threshold=args.event_threshold,
                        normal_id=NORMAL_ID,
                        time_window_sec=10.0,
                    )
                    combined = utils.stack_vertical(out_img, graph_img)
                    video_maker.add_frame(combined, source_frame_idx=frame_idx)

                # 로그 출력
                print("==============================")
                print(f"File                : {video_file}")
                print(f"Time                : {frame_idx}")
                print(f"Number of categories: {len(category_ids)}")
                # print(f"Time                : {t}/{max_frames} sec")
                print(f"Processing          : {frame_idx}/{max_frames}")
                print(f"Pre-processing time : {preprocess_time[-1]:.3f} sec")
                print(f"Inference time      : {inference_time[-1]:.3f} sec")
                print(f"Total time          : {total_time[-1]:.3f} sec")
                print(f"Predict             : {predicts.tolist()}")
                print(f"Result              : {sorted(alarms)}")
                print("==============================")     

        if show_video:
            video_maker.save()

        for key, vals in output_dict.items():
            if key == 'frame':
                continue
            ratio_dict[key] = np.mean(vals)

        output_dict = utils.interpolate_missing_frames(output_dict, orig_fps, max_frames)
        perf = {
            'video_length': duration_sec,
            'max_frames': max_frames,
            'Preprocess time (avg)': statistics.mean(preprocess_time),
            'Inference time (avg)': statistics.mean(inference_time),
            'Pre + Inf time (avg)': statistics.mean(total_time),
            'Predict class ratio': ratio_dict,
            'category_ids': category_ids.tolist(),
        }
        config = {
            'model': {'name': 'Perception Encoder', 'window_size': window_size,
                      'interval': interval, 'stride': stride},
            'path': {'video_path': video_path, 'csv_save_path': pred_path,
                     'config_save_path': pred_path, 'video_file': video_file},
            'performance': perf, 'dummy': {'split': split}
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

    # 추가
    parser.add_argument('-a', '--alarm_duration_threshold', type=int, default=2)
    parser.add_argument('-i', '--model_input_fps', type=int, default=2)
    parser.add_argument('-ss', '--save_speed', type=float, default=1)
    parser.add_argument('-t', '--text_json_path', type=str, default='./data/text_features.json')

    parser.add_argument('-c', '--category', required=True)
    parser.add_argument('-d', '--detail', default='', nargs='?')
    parser.add_argument('-s', '--save_video', action='store_true')
    parser.add_argument('-p', '--prompt', action='store_true')
    parser.add_argument("--classes", type=str2list, default=None, help="숫자 리스트 입력")
    parser.add_argument('--id_folder_matching', type=str, required=True,
                        help="{id: 샘플 이미지 폴더 경로} JSON 파일. id=0 은 normal 폴더 필수.")
    parser.add_argument('--event_threshold', type=float, default=0.5,
                        help="스케일링된 이벤트 스코어 임계값. 모든 이벤트가 이 값 미만이면 normal로 예측.")
    parser.add_argument('--split_size', type=int, default=1)
    parser.add_argument('--split_k', type=int, default=1)
    args = parser.parse_args()
    class_dict = {0: 'normal', 1: 'falldown', 2: 'fire', 3: 'smoke', 4: 'smoking'}
    main(
        video_path=args.video_path,
        text_json_path=args.text_json_path,
        model_path=args.model_path,
        class_dict=class_dict,
        window_size=3, interval=1, stride=1,
        queue_size=args.queue_size, alarm_duration_threshold=args.alarm_duration_threshold, model_input_fps=args.model_input_fps, save_speed=args.save_speed,
        output_path=os.path.join(args.output_path, f"{args.category}_{args.detail}"),
        split=(args.split_size, args.split_k), show_video=args.save_video,
        classes=args.classes,
        args=args
    )
