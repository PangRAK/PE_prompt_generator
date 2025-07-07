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
        description="Extract text features from prompts CSV using CLIP"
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
    args = parser.parse_args()

    csv_path = args.csv_path
    output_json = args.output_json

    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load prompts and classes
    print(f"loading prompts from {csv_path}...")
    df = pd.read_csv(csv_path, encoding='cp1252')
    prompts = df['prompt'].tolist()
    classes = df['class'].tolist()

    # initialize model and tokenizer
    print("loading CLIP model and tokenizer...")
    model = pe.CLIP.from_config("PE-Core-L14-336", pretrained=True).to(device)
    tokenizer = transforms.get_text_tokenizer(model.context_length)

    # tokenize prompts
    print(f"tokenizing {len(prompts)} prompts...")
    text_tokens = tokenizer(prompts).to(device)

    # extract text features
    print("extracting text features...")
    start = time.time()
    with torch.no_grad():
        text_features = model(text=text_tokens)[1]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # build list of dicts
    print("constructing data list...")
    data_list = []
    for cls, prompt, feat in zip(classes, prompts, text_features.cpu().tolist()):
        data_list.append({
            "class": cls,
            "prompt": prompt,
            "feature": feat
        })

    # save to JSON
    print(f"saving {len(data_list)} entries to JSON at {output_json}...")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(data_list, f, ensure_ascii=False, indent=4)

    print("saved text features successfully.")
    end = time.time()
    print(f"실행 시간: {end - start:.6f}초")


if __name__ == "__main__":
    main()
