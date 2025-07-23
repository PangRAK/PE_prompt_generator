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
from torch.nn.functional import interpolate

import cv2
from PIL import Image, ImageDraw
import numpy as np

import argparse
import math

import utils.utils as utils


import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import core.transforms.video_transform as video_transform

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import filters
from torch import nn
import matplotlib.pyplot as plt


import pdb

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def normalize(x: np.ndarray) -> np.ndarray:
    # Normalize to [0, 1].
    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()
    return x

# Modified from: https://github.com/salesforce/ALBEF/blob/main/visualization.ipynb
def getAttMap(img, attn_map, blur=True):
    if blur:
        attn_map = filters.gaussian_filter(attn_map, 0.02*max(img.shape[:2]))
    attn_map = normalize(attn_map)
    attn_map = cv2.resize(attn_map, (img.shape[1], img.shape[0]))
    cmap = plt.get_cmap('jet')
    attn_map_c = np.delete(cmap(attn_map), 3, 2)
    attn_map = 1*(1-attn_map**0.7).reshape(attn_map.shape + (1,))*img + \
            (attn_map**0.7).reshape(attn_map.shape+(1,)) * attn_map_c
    return attn_map

class Hook:
    """Attaches to a module and records its activations and gradients."""

    def __init__(self, module: nn.Module):
        self.data = None
        self.hook = module.register_forward_hook(self.save_grad)
        
    def save_grad(self, module, input, output):
        self.data = output
        output.requires_grad_(True)
        output.retain_grad()
        
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.hook.remove()
        
    @property
    def activation(self) -> torch.Tensor:
        return self.data
    
    @property
    def gradient(self) -> torch.Tensor:
        return self.data.grad


# Reference: https://arxiv.org/abs/1610.02391
def gradCAM(
    model: nn.Module,
    input: torch.Tensor,
    target: torch.Tensor,
    layer: nn.Module
) -> torch.Tensor:
    # Zero out any gradients at the input.
    if input.grad is not None:
        input.grad.data.zero_()
        
    # Disable gradient settings.
    requires_grad = {}
    for name, param in model.named_parameters():
        requires_grad[name] = param.requires_grad
        param.requires_grad_(False)
        
    # Attach a hook to the model at the desired layer.
    assert isinstance(layer, nn.Module)
    with Hook(layer) as hook:        
        # Do a forward and backward pass.
        output = model(input)
        output.backward(target)

        grad = hook.gradient.float()
        act = hook.activation.float()
    
        # Global average pool gradient across spatial dimension
        # to obtain importance weights.
        alpha = grad.mean(dim=(2, 3), keepdim=True)
        # Weighted combination of activation maps over channel
        # dimension.
        gradcam = torch.sum(act * alpha, dim=1, keepdim=True)
        # We only want neurons with positive influence so we
        # clamp any negative ones.
        gradcam = torch.clamp(gradcam, min=0)

    # Resize gradcam to input resolution.
    gradcam = interpolate(
        gradcam,
        input.shape[2:],
        mode='bicubic',
        align_corners=False)
    
    # Restore gradient settings.
    for name, param in model.named_parameters():
        param.requires_grad_(requires_grad[name])
        
    return gradcam

def main(
        video_path,
        text_json_path,
        class_dict,
        top_k,
        window_size,
        interval,
        stride,
        sampling_fps,
        output_path,
        split,
        show_video
    ):

    
    # model setting
    print("CLIP configs:", pe.CLIP.available_configs())
    model = pe.CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()  # Downloads from HF
    VideoTransform = video_transform.VideoTransform(model.image_size, normalize_img=True)
    tokenizer = transforms.get_text_tokenizer(model.context_length)
    
    # data load
    video_files = utils.get_video_files(video_path)

    if split is not None:
        total_files = len(video_files)
        chunk_size = math.ceil(total_files / split[0])

        start_idx = (split[1] - 1) * chunk_size
        end_idx = min(split[1] * chunk_size, total_files)

        video_files = video_files[start_idx:end_idx]
    
    with open(text_json_path, 'r', encoding='utf-8') as f:
        prompt_info_list = json.load(f)
        prompt_list = np.array([item['prompt'] for item in prompt_info_list])
        class_list = np.array([item['class'] for item in prompt_info_list])
        text_features = [item['feature'] for item in prompt_info_list]
        text_features = torch.tensor(text_features).cuda()
    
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

        # visual/text 전처리
        video_path, max_frames, s, e, fps = utils.build_video_info(video_file)
        video_length = max_frames / fps
        # 0.1초 간격으로 뽑을 것이니까 sampling_fps=10
        frames, sample_pos = VideoTransform.load_video(video_path, max_frames, sampling_fps, s, e)
        # transformed = VideoTransform((video_path, max_frames, s, e, None), sampling_fps=sampling_fps)[0].cuda()   

        video_maker = utils.VideoFromPIL(output_path = os.path.join(output_path, 'inference', os.path.basename(video_file)),
                                fps = fps)
        to_pil_image = torchvision.transforms.ToPILImage()

        pivot_att = None
        # inference
        time_sequence = np.arange(0, len(frames))
        for t in time_sequence:
            preprocess_s_time = time.time()
            try:
                transformed, (w, h) = utils.video_transform(frames[t:t+1], VideoTransform)
                transformed = transformed.cuda()
                # queue = torch.cat((queue, transformed), dim=0)
                # if len(queue) > window_size:
                #     queue = queue[1:]
                    
                image_input = transformed
            except:
                print("VIDEO INDEX ERROR!!!")
                pdb.set_trace()

            if image_input is None:
                print(f"Frame at {t}s could not be read.")
                continue
            
            preprocess_e_time = time.time()
            inference_s_time = time.time()
            with torch.no_grad(), torch.autocast("cuda"):
                image_features, _, logit_scale = model(image=image_input)
                indices = utils.sliding_window_indices(len(image_features), window_size, interval, stride)
                windows = [image_features[idx] for idx in indices]
                avr_pool = torch.stack([x.mean(dim=0) for x in windows])
                # text_score = (logit_scale * avr_pool @ text_features.T).softmax(dim=-1)[0]
                text_score = (logit_scale * avr_pool @ text_features.T)[0]
            top_vals, top_idxs = text_score.topk(top_k, largest=True, sorted=True)
            # top_idxs = top_idxs.cpu().numpy()
            top_idxs = np.where(prompt_list == 'Members of a few people are alarmed by fire on the left side near the conference hall in the afternoon.')[0]
            top_classes = class_list[top_idxs]
            top_prompts = prompt_list[top_idxs]
            top_score = text_score[top_idxs]
            cnt = Counter(top_classes)
            pred_class, freq = cnt.most_common(1)[0]
            class_name = class_dict[pred_class]
            
            
            
            
            #@markdown ---
            #@markdown #### CLIP model settings
            clip_model = "RN50" #@param ["RN50", "RN101", "RN50x4", "RN50x16"]
            saliency_layer = "conv1" #@param ["layer4", "layer3", "layer2", "layer1"]
            #@markdown ---
            #@markdown #### Visualization settings
            blur = True #@param {type:"boolean"}

            attn_map = gradCAM(
                model.visual,
                image_input,
                text_features[top_idxs].float(),
                getattr(model.visual, saliency_layer)
            )
            hm = attn_map.squeeze().detach().cpu().numpy()
            hm = cv2.resize(hm, (frames[t].shape[2], frames[t].shape[1]))
            hm = np.uint8(255 * (hm - hm.min()) / (hm.max() - hm.min() + 1e-6))
            cmap = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
            img_np = frames[t].squeeze().permute(1,2,0).cpu().numpy()  # RGB
            overlay = cv2.addWeighted(img_np, 0.6, cmap, 0.4, 0)
            
            # attn_map = attn_map.squeeze().detach().cpu().numpy()
            # input_image = frames[t].permute(1, 2, 0).numpy()
            # attn_map = getAttMap(input_image, attn_map, blur=False)
            
            
            inference_e_time = time.time()
        
        
            # 프레임 시각화
            if show_video:
                visual_img = to_pil_image(overlay)
                pil_img = utils.draw(visual_img,
                               top_prompts,
                               top_classes, 
                               top_score,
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
            print(f"Time                : {t}/{time_sequence[-1]} sec")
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
        "--category", "-c",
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
    
    class_dict = {0: 'normal',
                  1: 'falldown',
                  2: 'fire',
                  3: 'smoke',
                  4: 'cigarette'}
    
    # prompt_list = [{'class' : 0, 'prompt' : 'A photo of normal'},
    #                {'class' : 1, 'prompt' : 'A photo of smoky'},
    #                {'class' : 2, 'prompt' : 'A photo of falldown'},
    #                {'class' : 3, 'prompt' : 'A photo of fire'},]

    

    video_path = args.video_path
    output_path = args.output_path
    output_path = os.path.join(output_path, f'{category_name}_{detail_desc}')
    # video_path = "/workspace/nas_192/Coupang/fire/fixed_videos"
    # video_path = "/workspace/nas_192/Coupang/falldown/fixed_videos"
    
    text_json_path = "./data/text_features.json"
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
        class_dict=class_dict,
        top_k=top_k,
        window_size = window_size,
        interval = interval,
        stride = stride,
        sampling_fps = sampling_fps,
        output_path = output_path,
        split = split,
        show_video = show_video
    )

        
        
    