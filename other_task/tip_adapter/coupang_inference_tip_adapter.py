import time
import statistics
import os
import pdb
import json
from collections import defaultdict, Counter

import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as F
import torch.nn.functional as nn_F
import torch.nn as nn

import cv2
from PIL import Image, ImageDraw
import numpy as np

import argparse
import math

import utils.utils as utils


import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import core.transforms.video_transform as video_transform

from pia.ai.tasks.T2VRet.base import T2VRetConfig
from pia.model import PiaTorchModel

from collections import deque


import pdb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')




def main(
        video_path,
        text_json_path,
        visual_json_path,
        class_dict,
        top_k,
        window_size,
        interval,
        stride,
        sampling_fps,
        queue_size,
        output_path,
        split,
        show_video
    ):

    
    # model setting
    
    model_config = T2VRetConfig(
        use_half_precision=False,
        model_path=None,  # TODO : None 아니면 에러남
        device="cuda",
        tile_config=None,
        model_name="PE-Core-L14-336",
        temporal_size=1,
        img_size=[None, None],
    )
    model = PiaTorchModel(
        target_task="RET",
        target_model="PerceptionEncoder",
        config=model_config,
    )
    image_size = 336
    context_length = 32
    print("CLIP configs:", pe.CLIP.available_configs())
    
    # inference 준비 전에 슬라이딩 큐 초기화
    sliding_queue = deque(maxlen=queue_size)
    threshold = (queue_size + 1) // 2  # 절반 이상일 때
    
    # data load
    video_files = utils.get_video_files(video_path)

    if split is not None:
        total_files = len(video_files)
        chunk_size = math.ceil(total_files / split[0])

        start_idx = (split[1] - 1) * chunk_size
        end_idx = min(split[1] * chunk_size, total_files)

        video_files = video_files[start_idx:end_idx]
    
    # text_classes, prompt_list, text_features = utils.load_text_feature(text_json_path, [0,1])
    text_classes, prompt_list, text_features = utils.load_text_feature(text_json_path, [0,1,2,3])
    text_features = text_features.to(device='cuda', dtype=torch.float32)
    
    visual_dict = utils.load_json(visual_json_path)
    visual_classes = visual_dict['class']
    visual_features = visual_dict['feature'].to(device='cuda', dtype=torch.float32)
    
    
    visual_unique, visual_class_counts = np.unique(visual_classes, return_counts=True)
    visual_class_counts = torch.tensor(visual_class_counts).to(device='cuda', dtype=torch.float32)
    visual_labels = torch.from_numpy(visual_classes).long()
    visual_onehot = nn_F.one_hot(visual_labels, num_classes=len(visual_unique)).to(device='cuda', dtype=torch.float32)
    visual_adapter = nn.Linear(visual_features.shape[1], visual_features.shape[0], bias=False, dtype=torch.float32)
    visual_adapter.weight = nn.Parameter(visual_features)
    visual_adapter = visual_adapter.to(device='cuda', dtype=torch.float32)
    
    text_unique, text_class_counts = np.unique(text_classes, return_counts=True)
    text_class_counts = torch.tensor(text_class_counts).to(device='cuda', dtype=torch.float32)
    text_labels = torch.from_numpy(text_classes).long()
    text_onehot = nn_F.one_hot(text_labels, num_classes=len(text_unique)).to(device='cuda', dtype=torch.float32)
    text_adapter = nn.Linear(text_features.shape[1], text_features.shape[0], bias=False, dtype=torch.float32)
    text_adapter.weight = nn.Parameter(text_features)
    text_adapter = text_adapter.to(device='cuda', dtype=torch.float32)
    
    # ouput folder
    os.makedirs(output_path, exist_ok=True)  
    pred_path = os.path.join(output_path, 'inference')
    os.makedirs(pred_path, exist_ok=True)  
    pred_path = os.path.join(output_path, 'pred')
    os.makedirs(pred_path, exist_ok=True)  
    
    # inference
    for video_file in video_files:
        file_name = os.path.splitext(os.path.basename(video_file))[0]
        
        # initialization
        output_dict = defaultdict(list)
        ratio_dict = defaultdict(list)
        inference_time = []
        preprocess_time = []
        total_time = []
        queue = torch.tensor([]).cuda()

        # # visual/text 전처리
        vid = cv2.VideoCapture(video_file)
        fps = vid.get(cv2.CAP_PROP_FPS)
        sampling_fps = fps
        max_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            video_length = max_frames / fps
        except:
            continue
        video_sec = round(video_length)

        video_maker = utils.VideoFromPIL(output_path = os.path.join(output_path, 'inference', os.path.basename(video_file)),
                                fps = fps)
        to_pil_image = torchvision.transforms.ToPILImage()

        # inference
        # time_sequence = np.arange(0, len(frames))
        # time_sequence = np.arange(0, video_sec)
        # for t in time_sequence:
        frame_interval = 3
        t = 0
        while True:
            t += 1
            preprocess_s_time = time.time()
            ret, frame = vid.read()
            if ret : 
                transformed = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # transformed = cv2.GaussianBlur(transformed, (5, 5), 0)
            else : 
                break
            try:
                if t % frame_interval != 0:
                    continue
                # transformed, (w, h) = utils.video_transform(frames[t:t+1], VideoTransform)
                # transformed = transformed.cuda()
                
                # transformed = Image.fromarray(transformed)
                # transformed = image_transforms(transformed)
                    
                # image_input = transformed.unsqueeze(dim=0)
                image_input = np.expand_dims(transformed, axis=0)
            except:
                print("VIDEO INDEX ERROR!!!")
                pdb.set_trace()

            if image_input is None:
                print(f"Frame at {t}s could not be read.")
                continue
            
            preprocess_e_time = time.time()
            inference_s_time = time.time()
            with torch.no_grad():
            # with torch.no_grad(), torch.autocast("cuda"):
                image_features = model(video=image_input)
                image_features = image_features / image_features.norm(dim=-1)
                
                # text_score = (image_features @ text_features.T)[0]
                
                # top_vals, top_idxs = text_score.topk(top_k, largest=True, sorted=True)
                # top_idxs = top_idxs.cpu().numpy()
                # top_classes = text_classes[top_idxs]
                # top_prompts = prompt_list[top_idxs]
                # top_score = text_score[top_idxs]
                # cnt = Counter(top_classes)
                # raw_pred_class, freq = cnt.most_common(1)[0]
                
                
                # Tip-adapter
                beta, alpha = 1, 0.5
                visual_affinity = visual_adapter(image_features)
                text_affinity = text_adapter(image_features)
                # visual_affinity = image_features @ visual_features.t()
                # text_affinity = image_features @ text_features.t()
                
                
                values, indices = torch.topk(visual_affinity, 5, dim=1)
                mask = torch.zeros_like(visual_affinity).scatter_(1, indices, 1.0)
                visual_affinity = visual_affinity * mask
                
                values, indices = torch.topk(text_affinity, 10, dim=1)
                mask = torch.zeros_like(text_affinity).scatter_(1, indices, 1.0)
                text_affinity = text_affinity * mask
                
                visual_logits = ((-1) * (beta - beta * visual_affinity)).exp() @ visual_onehot
                text_logits = ((-1) * (beta - beta * text_affinity)).exp() @ text_onehot
                visual_logits = visual_logits / visual_class_counts
                text_logits = text_logits / text_class_counts
                tip_logits = visual_logits * (1 - alpha) + text_logits * alpha
            
            

            
            # image_features, _, logit_scale = model(image=image_input)
            # _, text_features, _ = model(text=text)

            # indices = utils.sliding_window_indices(len(image_features), window_size, interval, stride)
            # windows = [image_features[idx] for idx in indices]
            # avr_pool = torch.stack([x.mean(dim=0) for x in windows])
            # # text_score = (logit_scale * avr_pool @ text_features.T).softmax(dim=-1)[0]
            # text_score = (avr_pool @ text_features.T)[0]
                
            # top_vals, top_idxs = text_score.topk(top_k, largest=True, sorted=True)
            # top_idxs = top_idxs.cpu().numpy()
            # top_classes = text_classes[top_idxs]
            # top_prompts = prompt_list[top_idxs]
            # top_score = text_score[top_idxs]
            # cnt = Counter(top_classes)
            # raw_pred_class, freq = cnt.most_common(1)[0]

            # ## Sliding queue 적용
            # sliding_queue.append(raw_pred_class)
            # if len(sliding_queue) == queue_size:
            #     most_cls, freq = Counter(sliding_queue).most_common(1)[0]
            #     if freq >= threshold:
            #         pred_class = most_cls
            #     else:
            #         pred_class = raw_pred_class
            # else:
            #     # 큐가 가득 찰 때까지는 raw 예측 사용
            #     pred_class = raw_pred_class
            pred_class = int(tip_logits.argmax().cpu())
            
            # 결과 기록
            class_name = class_dict[pred_class]
            output_dict['frame'].append(t)
            for cls_num, cls_name in class_dict.items():
                if cls_num == pred_class:
                    output_dict[cls_name].append(1)
                else:
                    output_dict[cls_name].append(0)
            inference_e_time = time.time()
        
            # 프레임 시각화
            if show_video:
                frame = frame[..., [2, 1, 0]]
                tensor = torch.from_numpy(frame)        # -> (1944, 2592, 3)
                tensor = tensor.permute(2, 0, 1).contiguous()  # -> (3, 1944, 2592)
                visual_img = to_pil_image(torch.squeeze(tensor))
                pil_img = utils.draw(visual_img,
                               pred_class=pred_class,
                               output_path=(output_path, f'{file_name}.mp4'),
                               )
                video_maker.add_frame(pil_img)
        
            # 시간 측정
            preprocess_time.append(preprocess_e_time - preprocess_s_time)
            inference_time.append(inference_e_time - inference_s_time)
            total_time.append(inference_e_time - preprocess_s_time)
            # 로그 출력
            print("==============================")
            print(f"File                : {video_file}")
            print(f"FPS                 : {fps}")
            print(f"Frame interval      : {frame_interval}")
            print(f"Number of prompts   : {len(text_features)}")
            print(f"Time                : {t}/{max_frames} sec")
            print(f"Pre-processing time : {preprocess_e_time - preprocess_s_time:.3f} sec")
            print(f"Inference time      : {inference_e_time - inference_s_time:.3f} sec")
            print(f"Total time          : {inference_e_time - preprocess_s_time:.3f} sec")
            print(f"Result              : {class_name}")
            print("==============================")
            
            

        if show_video:
            video_maker.save()
            
        for key in output_dict:
            if key == 'frame':
                continue
            binary_list = np.array(output_dict[key])
            ratio_dict[key] = np.mean(binary_list)

        output_dict = utils.interpolate_missing_frames(output_dict, fps, max_frames)
                
        performance_dict = {
            'video_length' : video_length,
            'max_frames' : max_frames,
            'Preprocess time (avg)' : statistics.mean(preprocess_time),
            'Inference time (avg)' : statistics.mean(inference_time),
            'Pre + Inf time (avg)' : statistics.mean(total_time),
            'Predict class ratio' : ratio_dict,
        }


        config = {'model': {'name': 'Perception Encoder', 
                            'window_size' : window_size,
                            'interval' : interval,
                            'stride' : stride},
                'path': {'video_path' : video_path,
                        'csv_save_path' : pred_path,
                        'config_save_path' : pred_path,
                        'video_file' : video_file,},
                'performance': performance_dict,
                'dummy': {'split' : split}}
        
        utils.save_config(config, os.path.join(pred_path, file_name))
        utils.save_model_output(output_dict, os.path.join(pred_path, file_name))
        
        # # 비디오 로딩 및 설정
        # vr = OpenCVVideoReader(visdeo_file)
        # max_frame = len(vr)# - 1
        # fps = float(vr.get_avg_fps())
        # video_length = max_frame / fps
        # video_sec = round(video_length)

        
        


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_path", "-v",
        default=None,
        required=True,
    )
    parser.add_argument(
        "--output_path", "-o",
        default='./results',
        required=True,
    )
    parser.add_argument(
        "--topk", "-k",
        nargs='?',
        const='7',
        default='7',
        required=True,
    )
    parser.add_argument(
        "--queue_size", "-q",
        type=int,
        default=10,
        help="sliding queue 크기 (기본값: 10)"
    )
    parser.add_argument(
        "--category", "-c",
        required=True,
    )
    parser.add_argument(
        "--detail", "-d",
        nargs='?',
        const='',
        default='',
        required=True,
    )
    parser.add_argument(
        "--save_video", "-s",
        nargs='?',
        const=True,
        default=True,
    )
    args = parser.parse_args()
    
    category_name = args.category
    detail_desc = args.detail
    queue_size = args.queue_size
    
    class_dict = {0: 'normal',
                  1: 'falldown',
                  2: 'fire',
                  3: 'smoke',
                  4: 'smoking'}
    

    video_path = args.video_path
    output_path = args.output_path
    output_path = os.path.join(output_path, f'{category_name}_{detail_desc}')
    # video_path = "/workspace/nas_192/Coupang/fire/fixed_videos"
    # video_path = "/workspace/nas_192/Coupang/falldown/fixed_videos"
    
    text_json_path = "./data/text_features.json"
    visual_json_path = "./data/visual_features.json"
    top_k=int(args.topk)
    window_size = 3     # 윈도우 사이즈(초)
    interval = 1        # 윈도우 내에서 샘플링 수
    stride = 1          # stride
    sampling_fps = 10
    split = (1,1)
    show_video = True   # 비디오 시각화 여부, True시 time_interval과 무관하게 원본 fps값으로 고정

    main(
        video_path=video_path,
        text_json_path=text_json_path,
        visual_json_path=visual_json_path,
        class_dict=class_dict,
        top_k=top_k,
        window_size = window_size,
        interval = interval,
        stride = stride,
        sampling_fps = sampling_fps,
        queue_size=queue_size,
        output_path = output_path,
        split = split,
        show_video = show_video
    )

        
        
    