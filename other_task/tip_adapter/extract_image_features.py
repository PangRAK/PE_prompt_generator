import os
import json
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np

from pia.ai.tasks.T2VRet.base import T2VRetConfig
from pia.model import PiaTorchModel
import cv2

import pdb

def extract_and_save_features(
    root_dir: str,
    json_path: str,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    # 클래스 매핑
    class_map = {
        'normal': 0,
        'falldown': 1,
        'fire': 2,
        'smoke': 3,
    }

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


    # 이미지 전처리
    transform = T.Compose([
        T.ToTensor(),
    ])

    records = []
    # 각 카테고리 폴더 순회
    for category, class_idx in class_map.items():
        cat_dir = os.path.join(root_dir, category)
        if not os.path.isdir(cat_dir):
            continue

        for fname in os.listdir(cat_dir):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue

            img_path = os.path.join(cat_dir, fname)
            # 이미지 로드 & 전처리
            img = Image.open(img_path).convert('RGB')
            # transformed = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = transform(img)
            x = x.permute(1, 2, 0).contiguous()
            image_input = np.expand_dims(x, axis=0)
            image_input = (image_input * 255).astype('uint8')

            # 피쳐 추출
            with torch.no_grad():
                feat = model(video=image_input)                   # shape: [1, 2048]
            feat = feat / feat.norm(dim=-1)
            feat = feat.squeeze(0).cpu().numpy().tolist()

            # 레코드 추가
            records.append({
                'file_path': img_path,
                'class': class_idx,
                'feature': feat
            })

    # JSON으로 저장
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent='\t')

    print(f'done! saved {len(records)} items to {json_path}')

if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(
        description='extract image features and save to json'
    )
    p.add_argument(
        '--root_dir', '-i',
        required=True,
        help='images root directory'
    )
    p.add_argument(
        '--output_json', '-o',
        default='./data/image_features.json',
        help='output json path'
    )
    args = p.parse_args()

    extract_and_save_features(
        root_dir=args.root_dir,
        json_path=args.output_json
    )
