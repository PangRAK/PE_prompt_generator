import argparse
import torch
import pandas as pd
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import json
import time
import pdb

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
    parser.add_argument(
        "--model_name", "-m",
        default="PE-Core-L14-336",
        help="CLIP model name (e.g. PE-Core-S16-384, PE-Core-B16-224, PE-Core-L14-336, PE-Core-G14-448)"
    )
    args = parser.parse_args()

    csv_path = args.csv_path
    output_json = args.output_json
    batch_size = args.batch_size
    model_name = args.model_name

    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load prompts and classes
    print(f"loading prompts from {csv_path}...")
    df = pd.read_csv(csv_path, encoding='cp1252')
    prompts = df['prompt'].tolist()
    classes = df['class'].tolist()
    IDs = df['ID'].tolist()

    # initialize model and tokenizer
    print(f"loading CLIP model ({model_name}) and tokenizer...")
    model = pe.CLIP.from_config(model_name, pretrained=True).to(device)
    tokenizer = transforms.get_text_tokenizer(model.context_length)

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
        batch_IDs = IDs[start_idx:end_idx]

        print(f" processing batch {batch_idx + 1}/{num_batches} ({start_idx}:{end_idx})...")
        # tokenize batch
        text_tokens = tokenizer(batch_prompts).to(device)

        # extract and normalize features
        with torch.no_grad():
            text_features = model(text=text_tokens)[1]
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # collect results
        for cls, prompt, feat, ID in zip(batch_classes, batch_prompts, text_features.cpu().tolist(), batch_IDs):
            data_list.append({
                "class": cls,
                "prompt": None,
                "ID": ID,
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
    
# python /workspace/cheeun/bce5180/repo/perception_models/text_extractor.py \
#  --csv_path /workspace/cheeun/bce5180/repo/perception_models/data/prompts_all_v3_7.csv \
#  --output_json ./data/text_features.json \
#  --batch_size 1000 \
#  --model_name PE-Core-L14-336
