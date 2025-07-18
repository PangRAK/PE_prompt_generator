import argparse
import torch
import pandas as pd
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import json
import time

import pdb

from pia.ai.tasks.T2VRet.base import T2VRetConfig
from pia.model import PiaTorchModel

def main():
    # parse arguments
    parser = argparse.ArgumentParser(
        description="Extract text features from prompts CSV using CLIP in batches"
    )
    parser.add_argument(
        "--csv_path", "-i",
        required=True,
        help="path to the input CSV file containing prompts"
    )
    parser.add_argument(
        "--output_json", "-o",
        default="./data/text_features.json",
        help="path to the output JSON file to save features"
    )
    parser.add_argument(
        "--batch_size", "-b",
        type=int,
        default=1000,
        help="number of prompts to process per batch"
    )
    args = parser.parse_args()

    csv_path = args.csv_path
    output_json = args.output_json
    batch_size = args.batch_size

    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load prompts and classes
    print(f"loading prompts from {csv_path}...")
    df = pd.read_csv(csv_path, encoding='cp1252')
    prompts = df['prompt'].tolist()
    classes = df['class'].tolist()

    # initialize model and tokenizer
    print("loading CLIP model and tokenizer...")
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
    # model = pe.CLIP.from_config("PE-Core-L14-336", pretrained=True).to(device)
    # tokenizer = transforms.get_text_tokenizer(model.model.context_length)

    # prepare for batched extraction
    data_list = []
    total = len(prompts)
    num_batches = (total + batch_size - 1) // batch_size

    print(f"extracting text features in {num_batches} batches of up to {batch_size} prompts each...")
    start = time.time()
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total)
        batch_prompts = prompts[start_idx:end_idx]
        batch_classes = classes[start_idx:end_idx]

        print(f" processing batch {batch_idx + 1}/{num_batches} ({start_idx}:{end_idx})...")

        # extract and normalize features
        with torch.no_grad():
            text_features = model(text=batch_prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # collect results
        for cls, prompt, feat in zip(batch_classes, batch_prompts, text_features.cpu().tolist()):
            data_list.append({
                "class": cls,
                "prompt": prompt,
                "feature": feat
            })

    end = time.time()
    print(f"feature extraction completed in {end - start:.2f} seconds for {len(data_list)} prompts.")

    # save to JSON
    print(f"saving {len(data_list)} entries to JSON at {output_json}...")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(data_list, f, ensure_ascii=False, indent=4)

    print("saved text features successfully.")


if __name__ == "__main__":
    main()
