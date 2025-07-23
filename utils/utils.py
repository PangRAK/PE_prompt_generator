import os
import json
import glob
import pandas as pd
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def load_text_feature(json_path, target_class=None):
    """
    Load prompts and features from a JSON file, optionally filtering by target_class.

    Returns:
        class_list (np.ndarray), prompt_list (np.ndarray), text_features (torch.Tensor)
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        items = json.load(f)
    if target_class:
        items = [it for it in items if it['class'] in target_class]

    class_list = np.array([it['class'] for it in items])
    prompt_list = np.array([it['prompt'] for it in items])
    features_list = [it['feature'] for it in items]

    text_features = torch.tensor(features_list, dtype=torch.float32)
    return class_list, prompt_list, text_features


def sliding_window_indices(num_frames: int, window_size: int, interval: int, stride: int) -> list[list[int]]:
    """
    Generate lists of frame indices for sliding windows over a sequence.
    """
    half = window_size // 2
    offset = -half * interval
    max_i = (num_frames - 1) // stride
    windows = []
    for i in range(max_i + 1):
        start = i * stride + offset
        idxs = []
        for j in range(window_size):
            idx = start + j * interval
            if 0 <= idx < num_frames:
                idxs.append(idx)
        windows.append(idxs)
    return windows


def get_video_files(folder_path: str, extensions: tuple[str, ...] = ('.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.MOV')) -> list[str]:
    """
    Return a list of all video file paths in a folder matching given extensions.
    """
    video_files = []
    for ext in extensions:
        video_files.extend(glob.glob(os.path.join(folder_path, f'*{ext}')))
    return video_files


def interpolate_missing_frames(data: dict, fps: float, max_frame: int) -> dict:
    """
    Fill missing frame entries by forward/backward fill based on original fps.
    """
    df = pd.DataFrame.from_dict(data)
    all_frames = pd.DataFrame({'frame': range(df['frame'].min(), max_frame)})
    df_filled = all_frames.merge(df, on='frame', how='left')
    limit = int(fps / 2)
    df_interp = df_filled.fillna(method='ffill', limit=limit).fillna(method='bfill', limit=limit)
    df_interp = df_interp.fillna(method='ffill').fillna(method='bfill').astype(int)
    df_interp = df_interp[:max_frame]
    return df_interp.to_dict(orient='list')


def save_config(config: dict, output_path: str):
    """
    Save configuration dict as a JSON file.
    """
    os.makedirs(os.path.dirname(output_path + '.json'), exist_ok=True)
    with open(output_path + '.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def save_model_output(output: dict, output_path: str):
    """
    Save model output dict as a CSV file.
    """
    os.makedirs(os.path.dirname(output_path + '.csv'), exist_ok=True)
    df = pd.DataFrame.from_dict(output)
    df.to_csv(output_path + '.csv', index=False)


class VideoFromPIL:
    """
    Accumulate PIL images and save as a video at a specified fps.
    """
    def __init__(self, output_path: str, fps: int = 2):
        self.output_path = output_path
        self.fps = fps
        self.frames = []
        self.size = None

    def add_frame(self, pil_image: Image.Image):
        if self.size is None:
            self.size = pil_image.size
        elif pil_image.size != self.size:
            pil_image = pil_image.resize(self.size)
        self.frames.append(pil_image)

    def save(self):
        if not self.frames:
            raise RuntimeError('No frames to save.')
        width, height = self.size
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (width, height))
        for img in self.frames:
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            out.write(frame)
        out.release()


def draw(
    visual_img: Image.Image,
    prompt_list, class_list, text_probs,
    predicts: int,
    alarms: list[int] = None,
    dq_state: dict[int,int] = None,
    queue_size: int = None,
    output_path=None
) -> Image.Image:
    """
    Draw top prompts, predictions, sliding-queue state, and alarms on a PIL image.
    """
    img = Image.fromarray(visual_img) if isinstance(visual_img, np.ndarray) else visual_img.copy()
    draw_ctx = ImageDraw.Draw(img)
    w, h = img.size

    if dq_state is not None and queue_size is not None:
        font_q = ImageFont.truetype('./utils/arial.ttf', size=int(h/40))
        y0 = 5
        for cat, count in dq_state.items():
            label = {0:'normal',1:'falldown',2:'fire',3:'smoke',4:'smoking'}.get(cat, 'unknown')
            text = f"{label}:{count}/{queue_size}"
            draw_ctx.text((5, y0), text, font=font_q, fill=(255,255,0))
            bbox_q = draw_ctx.textbbox((5, y0), text, font=font_q)
            y0 += (bbox_q[3] - bbox_q[1]) + 2

    probs = text_probs.detach().cpu().numpy()
    idxs = probs.argsort()[::-1]
    sorted_items = [(prompt_list[i], probs[i], class_list[i]) for i in idxs]

    font = ImageFont.truetype('./utils/arial.ttf', size=int(h/45))
    padding = int(h/120)
    y = padding
    color_map = {0: (255,255,255), 1: (0,255,0), 2: (255,0,0), 3: (0,0,255), 4: (210,105,30)}

    for desc, prob, cls in sorted_items:
        text = f"{desc}: {prob:.4f}"
        bbox = draw_ctx.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = w - padding - text_w
        draw_ctx.rectangle([x, y, x+text_w, y+text_h], fill=(0,0,0))
        draw_ctx.text((x, y), text, font=font, fill=color_map.get(cls, (255,255,255)))
        y += text_h + 5
    
#    if len(predicts) != 0:
#        label_map = {0: 'normal', 1:'falldown', 2:'fire', 3:'smoke', 4:'smoking'}
        
        # label = label_map.get(pred_class, '')
#        label_text = " ".join(label_map[idx] for idx in predicts)
        
#        bbox = draw_ctx.textbbox((0, 0), label_text, font=font)
#        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
#        pad = 4
#        draw_ctx.rectangle([0, h-text_h-2*pad, text_w+2*pad, h], fill="red")
#        draw_ctx.text((pad, h-text_h-pad), label_text, fill=(255,255,255), font=font)

    if len(alarms) != 0:
        border = int(h/120)
        for i in range(border):
            draw_ctx.rectangle([i, i, w-1-i, h-1-i], outline="red")
            
        font_a = ImageFont.truetype("./utils/arial.ttf", size=int(h/30))
        y1 = 5 + (len(dq_state) if dq_state else 0) * int(h/40) + 5
        
        text = "[ALARM] "
        for cat in alarms:
            label = {1:"falldown",2:"fire",3:"smoke",4:"smoking"}.get(cat, "unknown")
            text += f"{label.upper()} "
        draw_ctx.text((5, y1), text, font=font_a, fill=(255,0,0))
        bbox_a = draw_ctx.textbbox((5, y1), text, font=font_a)
        y1 += (bbox_a[3] - bbox_a[1]) + 2

    return img
