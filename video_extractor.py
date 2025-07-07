import os
import json
import torch
from pathlib import Path
from PIL import Image
import utils.utils as utils
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import core.transforms.video_transform as video_transform
import pdb

# -- settings ------------------------------------------------------------
dataset_dir  = Path("/workspace/nas_192/Coupang/for_visualization")
output_file  = Path("./results/visual_features.json")
sampling_fps = 10

# class name → label map
class_map = {
    "normal":   0,
    "falldown": 1,
    "fire":     2,
    "smoke":    3,
}

# make sure output folder exists
output_file.parent.mkdir(parents=True, exist_ok=True)

# load model & transforms
print("CLIP configs:", pe.CLIP.available_configs())
model      = pe.CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()
preprocess = video_transform.get_video_transform(model.image_size)
tokenizer  = transforms.get_text_tokenizer(model.context_length)

results = []

# iterate through each class folder
for class_name, label in class_map.items():
    class_folder = dataset_dir / class_name
    if not class_folder.exists():
        print(f"warning: folder not found: {class_folder}")
        continue

    # process each video file
    for video_path in class_folder.glob("*.mp4"):
        # build video info and load frames (no .cuda() yet)
        # vp, max_frames, s, e, fps = utils.build_video_info(str(video_path))
        # frames = preprocess((vp, max_frames, s, e, None), sampling_fps=sampling_fps)[0]  # CPU tensor: (N,3,H,W)
        
        VideoTransform = video_transform.VideoTransform(model.image_size, normalize_img=True)
        video_path, max_frames, s, e, fps = utils.build_video_info(video_path)
        frames, sample_pos = VideoTransform.load_video(video_path, max_frames, 10, s, e)
        video_input, (w, h) = utils.video_transform(frames, VideoTransform)
        video_input = video_input.cuda()
        
        features_list = []
        # process one frame at a time
        for idx in range(video_input.shape[0]):
            frame = video_input[idx].unsqueeze(0).cuda()       # make batch-size=1
            with torch.no_grad(), torch.autocast("cuda"):
                feat, _, _ = model(image=frame)          # feat: (1, D)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            features_list.append(feat.cpu().squeeze(0))   # to CPU, remove batch dim

        # stack all frame-features into a (N, D) tensor
        image_features = torch.stack(features_list, dim=0)

        # collect result
        results.append({
            "file_path": str(video_path),
            "class":     label,
            "feature":   image_features.tolist()
        })
        print(f"processed {video_path.name}, class={class_name} ({label}), frames={image_features.shape[0]}")
        del frames, image_features, features_list

# save all features to a single JSON
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=4)

print(f"saved features for {len(results)} videos to {output_file}")
