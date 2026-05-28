import time
import statistics
import os
from typing import Tuple
from collections import defaultdict, deque, Counter

import torch
import torchvision
from torchvision.transforms import functional as F
import cv2
from PIL import Image, ImageDraw
import numpy as np
import argparse
import math

import utils.utils as utils
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
# from pia.ai.tasks.T2VRet.base import T2VRetConfig
# from pia.model import PiaTorchModel
from utils.trt_load import TRTInference
from utils.trt_utils import preprocess_image
from download.model_setup import setup_model_and_engine

import pdb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

def main(
        video_path,
        text_json_path,
        model_path,
        class_dict,
        top_k,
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
    context_length = 32
    print('CLIP configs:', pe.CLIP.available_configs())
    tokenizer = transforms.get_text_tokenizer(context_length)
    image_transforms = transforms.get_image_transform(image_size)
    
    if classes is None:
        ID_list, class_list, prompt_list, text_features = utils.load_text_feature(text_json_path)
        categories = list(class_dict.keys())
    else:
        categories = [int(c) for c in classes]
        ID_list, class_list, prompt_list, text_features = utils.load_text_feature(text_json_path, categories)

    text_features = text_features.cuda()

    print(list(class_dict.keys()))
    print(categories)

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
        event_manager = PEEventStateManager(categories, queue_size=queue_size, threshold=alarm_duration_threshold)
        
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
                scores = (avr @ text_features.T)[0]

                # scores를 정렬
                sorted_indices = torch.argsort(scores, descending=True)
                
                # ID 기준 중복 제거하며 top_k 선택
                selected_indices = []
                seen_ids = set()
                
                for idx in sorted_indices:
                    idx = idx.item() # Tensor 안의 스칼라를 꺼내서 int type으로 바꿈
                    cur_id = ID_list[idx]  # 순서 보존된 ID_list에서 가져옴
                    
                    if cur_id == 0:
                        selected_indices.append(idx)
                    else:
                        if cur_id not in seen_ids:
                            seen_ids.add(cur_id)
                            selected_indices.append(idx)

                    if len(selected_indices) >= top_k:
                        break

                top_idxs = selected_indices 

                ###
                top_classes = class_list[top_idxs]
                top_prompts = prompt_list[top_idxs]
                top_score = scores[top_idxs]
                
                counts_topk = np.bincount(list(top_classes), minlength = len(class_dict.keys()))
                predicts = np.where(counts_topk == counts_topk.max())[0] # 인덱스 반환
                
                # 쓰레시홀드 알람
                alarms = event_manager.update(predicts)
                dq_state = {cat: sum(dq) for cat, dq in event_manager.duration_queue.items()}
                t2 = time.time()

                output_dict['frame'].append(int(frame_idx))
                for cls_num, cls_name in class_dict.items():
                    output_dict[cls_name].append(1 if cls_num in alarms and cls_name != 0 else 0)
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
                        top_prompts,
                        top_classes,
                        top_score,
                        predicts,
                        alarms,
                        dq_state=dq_state,
                        queue_size=queue_size,
                        output_path=(output_path, f"{file_name}.mp4"),
                        show_prompt=args.prompt
                    )
                    video_maker.add_frame(out_img, source_frame_idx=frame_idx)

                # 로그 출력
                print("==============================")
                print(f"File                : {video_file}")
                print(f"Time                : {frame_idx}")
                print(f"Number of prompts   : {len(text_features)}")
                # print(f"Time                : {t}/{max_frames} sec")
                print(f"Processing          : {frame_idx}/{max_frames}")
                print(f"Pre-processing time : {preprocess_time[-1]:.3f} sec")
                print(f"Inference time      : {inference_time[-1]:.3f} sec")
                print(f"Total time          : {total_time[-1]:.3f} sec")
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
    parser.add_argument('-k', '--topk', type=int, default=7, required=True)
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
    parser.add_argument('--split_size', type=int, default=1)
    parser.add_argument('--split_k', type=int, default=1)
    args = parser.parse_args()
    class_dict = {0: 'normal', 1: 'falldown', 2: 'fire', 3: 'smoke', 4: 'smoking'}
    main(
        video_path=args.video_path,
        text_json_path=args.text_json_path,
        model_path=args.model_path,
        class_dict=class_dict,
        top_k=args.topk,
        window_size=3, interval=1, stride=1,
        queue_size=args.queue_size, alarm_duration_threshold=args.alarm_duration_threshold, model_input_fps=args.model_input_fps, save_speed=args.save_speed,
        output_path=os.path.join(args.output_path, f"{args.category}_{args.detail}"),
        split=(args.split_size, args.split_k), show_video=args.save_video,
        classes=args.classes,
        args=args
    )
