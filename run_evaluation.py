# run_evaluation.py
# -*- coding: utf-8 -*-
"""
- 입력: video_eval_results.csv (columns: video_name, GT_class, pred_class, eval_result)
- 출력: summary.csv (metric,value)
  포함 항목: num_videos, TP, FP, TN, FN, precision, recall, f1_score
"""

import csv
import argparse
from collections import Counter
from typing import Tuple

def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def read_confusion_from_csv(input_csv: str) -> Tuple[Counter, int]:
    # 구분자 자동 감지
    with open(input_csv, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.get_dialect("excel")
        reader = csv.DictReader(f, dialect=dialect)

        required_cols = {"eval_result"}
        if not required_cols.issubset({(c or "").strip() for c in (reader.fieldnames or [])}):
            raise ValueError(f"[ERROR] CSV must contain column(s): {sorted(required_cols)}")

        cnt = Counter({"TP": 0, "FP": 0, "TN": 0, "FN": 0})
        total_rows = 0
        for row in reader:
            total_rows += 1
            key = (row.get("eval_result") or "").strip().upper()
            if key in cnt:
                cnt[key] += 1
        return cnt, total_rows

def write_summary(output_csv: str, num_videos: int, cnt: Counter, precision: float, recall: float, f1: float):
    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        # 요청대로 헤더 다음 줄에 비디오 갯수 기록
        w.writerow(["num_videos", num_videos])
        w.writerow(["TP", cnt["TP"]])
        w.writerow(["FP", cnt["FP"]])
        w.writerow(["TN", cnt["TN"]])
        w.writerow(["FN", cnt["FN"]])
        w.writerow(["precision", f"{precision:.6f}"])
        w.writerow(["recall", f"{recall:.6f}"])
        w.writerow(["f1_score", f"{f1:.6f}"])

def main():
    parser = argparse.ArgumentParser(description="Summarize precision/recall/F1 from video-level eval CSV.")
    parser.add_argument("-i", "--input", default="/workspace/nas_192/KTR/results/temp/video_eval_results.csv", help="Path to input CSV (video_eval_results.csv)")
    parser.add_argument("-o", "--output", default="./summary.csv", help="Path to output summary CSV")
    args = parser.parse_args()

    cnt, num_videos = read_confusion_from_csv(args.input)
    tp, fp, tn, fn = cnt["TP"], cnt["FP"], cnt["TN"], cnt["FN"]
    precision, recall, f1 = compute_metrics(tp, fp, tn, fn)

    write_summary(args.output, num_videos, cnt, precision, recall, f1)

    print("[SUMMARY]")
    print(f"  num_videos: {num_videos}")
    print(f"  TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
    print(f"  Precision: {precision:.6f}")
    print(f"  Recall   : {recall:.6f}")
    print(f"  F1-score : {f1:.6f}")
    print(f"\nSaved -> {args.output}")

if __name__ == "__main__":
    main()
