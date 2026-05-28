import argparse
import csv
from pathlib import Path


def read_csv_labels(csv_path: Path) -> dict[int, int]:
    frame_to_label: dict[int, int] = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as infile:
        reader = csv.DictReader(infile)
        if reader.fieldnames is None:
            raise ValueError(f"헤더를 읽을 수 없습니다: {csv_path}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        if "frame" not in fieldnames:
            raise ValueError(
                f"'frame' 컬럼이 없습니다: {csv_path}, 현재 헤더: {fieldnames}"
            )

        label_columns = [name for name in fieldnames if name != "frame"]
        if not label_columns:
            raise ValueError(f"라벨 컬럼이 없습니다: {csv_path}")
        label_column = label_columns[0]

        for row in reader:
            frame_raw = (row.get("frame") or "").strip()
            label_raw = (row.get(label_column) or "").strip()
            if frame_raw == "" or label_raw == "":
                continue
            frame_idx = int(frame_raw)
            label = int(float(label_raw))
            frame_to_label[frame_idx] = 1 if label != 0 else 0

    return frame_to_label


def collect_pairs(pred_dir: Path, gt_dir: Path) -> tuple[list[int], list[int], list[str], list[str]]:
    pred_files = {p.name: p for p in pred_dir.glob("*.csv")}
    gt_files = {p.name: p for p in gt_dir.glob("*.csv")}

    common_names = sorted(set(pred_files.keys()) & set(gt_files.keys()))
    pred_only = sorted(set(pred_files.keys()) - set(gt_files.keys()))
    gt_only = sorted(set(gt_files.keys()) - set(pred_files.keys()))

    y_true: list[int] = []
    y_pred: list[int] = []

    for name in common_names:
        pred_labels = read_csv_labels(pred_files[name])
        gt_labels = read_csv_labels(gt_files[name])
        common_frames = sorted(set(pred_labels.keys()) & set(gt_labels.keys()))
        for frame_idx in common_frames:
            y_true.append(gt_labels[frame_idx])
            y_pred.append(pred_labels[frame_idx])

    return y_true, y_pred, pred_only, gt_only


def confusion_counts(y_true: list[int], y_pred: list[int]) -> tuple[int, int, int, int]:
    tp = fp = fn = tn = 0
    for gt, pr in zip(y_true, y_pred):
        if gt == 1 and pr == 1:
            tp += 1
        elif gt == 0 and pr == 1:
            fp += 1
        elif gt == 1 and pr == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="모델 출력 CSV 폴더와 GT CSV 폴더를 비교하여 F1, recall, precision, accuracy를 계산합니다."
    )
    parser.add_argument(
        "--pred-dir",
        required=True,
        help="모델 출력 CSV 파일들이 있는 폴더 경로",
    )
    parser.add_argument(
        "--gt-dir",
        required=True,
        help="GT CSV 파일들이 있는 폴더 경로",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)

    if not pred_dir.is_dir():
        raise NotADirectoryError(f"pred 폴더가 아닙니다: {pred_dir}")
    if not gt_dir.is_dir():
        raise NotADirectoryError(f"gt 폴더가 아닙니다: {gt_dir}")

    y_true, y_pred, pred_only, gt_only = collect_pairs(pred_dir, gt_dir)

    if not y_true:
        raise RuntimeError("비교 가능한 프레임 쌍이 없습니다. 파일명 / frame 정렬을 확인하세요.")

    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    total = tp + fp + fn + tn

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, total)

    print(f"pred dir : {pred_dir}")
    print(f"gt dir   : {gt_dir}")
    print(f"비교 프레임 수: {total}")
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"precision: {precision:.4f}")
    print(f"recall   : {recall:.4f}")
    print(f"f1-score : {f1:.4f}")
    print(f"accuracy : {accuracy:.4f}")

    if pred_only:
        print(f"[경고] GT에 없는 pred 파일 {len(pred_only)}개 (앞 5개): {pred_only[:5]}")
    if gt_only:
        print(f"[경고] pred에 없는 GT 파일 {len(gt_only)}개 (앞 5개): {gt_only[:5]}")


if __name__ == "__main__":
    main()
