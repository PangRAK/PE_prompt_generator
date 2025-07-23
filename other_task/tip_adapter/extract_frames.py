import os
import glob
import json
import cv2
import argparse
import numpy as np

def extract_key_frames(json_path, output_dir, k, target_cat):
    base_name, _ = os.path.splitext(os.path.basename(json_path))
    video_path = os.path.join(os.path.dirname(json_path), base_name + ".mp4")

    # load json
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    clips_dict   = data["clips"]
    total_frames = data["video_info"]["total_frame"]

    # build full list of clip segments for normal segmentation
    all_segments = [(info["timestamp"][0], info["timestamp"][1]) for info in clips_dict.values()]
    all_segments.sort(key=lambda x: x[0])

    # compute normal segments (outside any clip)
    normal_segs = []
    prev_end = 0
    for s, e in all_segments:
        if s > prev_end:
            normal_segs.append((prev_end, s))
        prev_end = max(prev_end, e)
    if prev_end < total_frames:
        normal_segs.append((prev_end, total_frames))

    # filter only the clips of the given category
    filtered_clips = [
        (name, info) 
        for name, info in clips_dict.items() 
        if info["category"] == target_cat
    ]

    n_clips = len(filtered_clips)
    n_norm  = len(normal_segs)

    # require at least k in both
    if n_clips < k or n_norm < k:
        print(f"skipping {base_name}: need ≥{k} '{target_cat}' clips and ≥{k} normal segments "
              f"(found {n_clips} clips, {n_norm} normals)")
        return

    # make output dirs for this category + normal
    os.makedirs(os.path.join(output_dir, target_cat), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "normal"),   exist_ok=True)

    # open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"error: cannot open video {video_path}")
        return

    # sample k from the target category clips
    clip_idxs = np.linspace(0, n_clips - 1, num=k).round().astype(int)
    for idx in clip_idxs:
        clip_name, info = filtered_clips[idx]
        s, e = info["timestamp"]
        mid = (s + e) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        if not ret:
            print(f"warning: failed to read frame {mid} in {base_name}")
            continue
        out_path = os.path.join(output_dir, target_cat, f"{base_name}_{clip_name}_{mid}.jpg")
        cv2.imwrite(out_path, frame)

    # sample k from normal segments
    norm_idxs = np.linspace(0, n_norm - 1, num=k).round().astype(int)
    for i, idx in enumerate(norm_idxs, start=1):
        s, e = normal_segs[idx]
        mid = (s + e) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        if not ret:
            print(f"warning: failed to read frame {mid} in {base_name}")
            continue
        out_path = os.path.join(output_dir, "normal", f"{base_name}_normal_{i}_{mid}.jpg")
        cv2.imwrite(out_path, frame)

    cap.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="batch-extract k frames for one category + normal from all JSON/mp4 pairs"
    )
    parser.add_argument(
        "input_dir",
        help="directory containing JSON (& corresponding .mp4) files"
    )
    parser.add_argument(
        "-o", "--output_dir",
        default=".",
        help="base directory to save extracted images"
    )
    parser.add_argument(
        "-k", "--num_samples",
        type=int, default=1,
        help="number of samples per category and normal (default: 1)"
    )
    parser.add_argument(
        "-c", "--category",
        required=True,
        choices=["falldown", "fire", "smoke", "smoking"],
        help="which video_clip category to extract (plus normal)"
    )
    args = parser.parse_args()

    # find all json files
    json_paths = glob.glob(os.path.join(args.input_dir, "*.json"))
    print(f"found {len(json_paths)} JSON file{'s' if len(json_paths)!=1 else ''} in '{args.input_dir}'")

    for jp in json_paths:
        print(f"processing {os.path.basename(jp)} ...")
        extract_key_frames(jp, args.output_dir, args.num_samples, args.category)
