import time
import statistics
import os
import json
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
from pia.ai.tasks.T2VRet.base import T2VRetConfig
from pia.model import PiaTorchModel

import pdb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

    model_config = T2VRetConfig(
        use_half_precision=False,
        model_path=None,
        device='cuda',
        tile_config=None,
        model_name='PE-Core-L14-336',
        temporal_size=1,
        img_size=[None, None],
    )
    model = PiaTorchModel(
        target_task='RET',
        target_model='PerceptionEncoder',
        config=model_config,
    )
    image_size = 336
    context_length = 32
    print('CLIP configs:', pe.CLIP.available_configs())
    tokenizer = transforms.get_text_tokenizer(context_length)
    image_transforms = transforms.get_image_transform(image_size)

    if classes == None:
        ID_list, class_list, prompt_list, text_features = utils.load_text_feature(text_json_path)
    else:
        ID_list, class_list, prompt_list, text_features = utils.load_text_feature(text_json_path, classes)
    text_features = text_features.cuda()

    categories = list(class_dict.keys())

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

        count = model_input_fps * int(max_frames / orig_fps)
        frame_indices = np.linspace(0, max_frames - 1, count, endpoint=True).astype(int)
        print(frame_indices)

        video_maker = utils.VideoFromPIL(
            output_path=os.path.join(output_path, 'inference', os.path.basename(video_file)),
            model_input_fps=model_input_fps, save_speed=save_speed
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

                # BGR->RGB
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # h, w, c = img_rgb.shape  # (1080, 1920, 3)
                # # crop할 영역 크기 (1/4 크기)
                # crop_h, crop_w = h // 3, w // 3  
                # # 시작 좌표 (중앙 기준)
                # start_y = (h - crop_h) // 2
                # start_x = (w - crop_w) // 2
                # # 끝 좌표
                # end_y = start_y + crop_h
                # end_x = start_x + crop_w
                # img_rgb = img_rgb[start_y:end_y, start_x:end_x, :]
                # pdb.set_trace()

                image_input = np.expand_dims(img_rgb, axis=0)
                t1 = time.time()

                # inference
                features = model(video=image_input)
                features = features / features.norm(dim=-1)
                idxs = utils.sliding_window_indices(len(features), window_size, interval, stride)
                windows = [features[i] for i in idxs]
                avr = torch.stack([w.mean(dim=0) for w in windows])
                scores = (avr @ text_features.T)[0]
                
                ###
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
                    img_bgr = frame[..., ::-1].copy()
                    tensor = torch.from_numpy(img_bgr).permute(2, 0, 1).contiguous()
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
                    video_maker.add_frame(out_img)
                    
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
        class_dict=class_dict,
        top_k=args.topk,
        window_size=3, interval=1, stride=1,
        queue_size=args.queue_size, alarm_duration_threshold=args.alarm_duration_threshold, model_input_fps=args.model_input_fps, save_speed=args.save_speed,
        output_path=os.path.join(args.output_path, f"{args.category}_{args.detail}"),
        split=(args.split_size, args.split_k), show_video=args.save_video,
        classes=args.classes,
        args=args
    )
