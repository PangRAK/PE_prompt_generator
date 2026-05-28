"""
analysis CSV (프레임별 이벤트 IoU)와 GT CSV (프레임별 0/1 라벨)을 비교하여
이벤트별 최적 IoU 임계값을 찾는 스크립트.

규칙:
  - 임계값(threshold) 보다 IoU가 낮으면 알림 (positive prediction)
  - 임계값보다 IoU가 높거나 같으면 이벤트 아님 (negative prediction)

입력:
  --analysis_path : 01_TuningFree_v2.py --analysis 실행 결과 폴더 (frame, <event>... 컬럼의 IoU CSV)
  --gt_paths      : 이벤트별 GT 폴더 매핑. 형식: "falldown=/path/.../falldown,fire=/path/.../fire,..."
                    각 폴더의 CSV는 (frame, <event>) 0/1 컬럼을 가지며 파일명 stem이 analysis와 매칭됨.

출력:
  --output_path/threshold_sweep_<event>.csv : 임계값별 (TP/FP/TN/FN, precision, recall, f1, accuracy)
  --output_path/best_thresholds.json        : 이벤트별 최적 임계값 요약
"""

import os
import sys
import json
import glob
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


def parse_gt_paths(spec: str) -> dict:
    """
    "falldown=/p1,fire=/p2,smoke=/p3" 형식의 문자열을 {event: path} dict 로 파싱.
    값 안에 '=' 이 들어가지 않는다고 가정. 공백은 trim.
    """
    out = {}
    for token in spec.split(','):
        token = token.strip()
        if not token:
            continue
        if '=' not in token:
            raise ValueError(f"--gt_paths 항목 형식 오류: '{token}' (event=path 형식)")
        ev, path = token.split('=', 1)
        out[ev.strip()] = path.strip()
    if not out:
        raise ValueError("--gt_paths 가 비어있습니다.")
    return out


def collect_pairs(analysis_dir: str, gt_paths: dict) -> dict:
    """
    분석 CSV와 이벤트별 GT CSV를 파일명 stem 기준으로 매칭하고,
    각 이벤트별로 (IoU, GT_label) 리스트를 누적해 반환.

    - 이벤트별 GT 폴더가 다름 (gt_paths[event] → 폴더 경로).
    - 분석 CSV의 sampled frame만 평가 대상. GT는 그 프레임 번호로 lookup.
    - GT CSV에 해당 이벤트 컬럼이 없거나 프레임이 없으면 라벨 0 으로 간주.
    """
    events = list(gt_paths.keys())
    pairs = {ev: {'iou': [], 'label': [], 'files': [], 'missing_gt': 0} for ev in events}

    a_files = sorted(glob.glob(os.path.join(analysis_dir, '*.csv')))
    if not a_files:
        raise FileNotFoundError(f"No analysis CSVs in {analysis_dir}")

    for a_path in a_files:
        stem = os.path.splitext(os.path.basename(a_path))[0]
        a_df = pd.read_csv(a_path)
        if 'frame' not in a_df.columns:
            print(f"[skip] frame column missing in analysis: {stem}")
            continue

        for ev in events:
            if ev not in a_df.columns:
                continue
            g_path = os.path.join(gt_paths[ev], stem + '.csv')
            if not os.path.exists(g_path):
                pairs[ev]['missing_gt'] += 1
                continue

            g_df = pd.read_csv(g_path)
            if 'frame' not in g_df.columns:
                print(f"[skip] frame column missing in GT({ev}): {stem}")
                continue
            g_df = g_df.set_index('frame')

            ev_iou = a_df[ev].to_numpy(dtype=np.float64)
            frames = a_df['frame'].to_numpy(dtype=np.int64)

            if ev in g_df.columns:
                labels = np.array([
                    int(g_df[ev].loc[f]) if f in g_df.index else 0
                    for f in frames
                ], dtype=np.int64)
            else:
                labels = np.zeros(len(frames), dtype=np.int64)

            pairs[ev]['iou'].append(ev_iou)
            pairs[ev]['label'].append(labels)
            pairs[ev]['files'].append(stem)

    out = {}
    for ev in events:
        if not pairs[ev]['iou']:
            print(f"[warn] event '{ev}': matched 0 files "
                  f"(missing GT for {pairs[ev]['missing_gt']} analysis files)")
            continue
        out[ev] = {
            'iou': np.concatenate(pairs[ev]['iou']),
            'label': np.concatenate(pairs[ev]['label']),
            'n_files': len(pairs[ev]['files']),
            'missing_gt': pairs[ev]['missing_gt'],
            'gt_path': gt_paths[ev],
        }
    return out


def sweep_thresholds(iou: np.ndarray, label: np.ndarray,
                     thr_min: float, thr_max: float, thr_step: float) -> pd.DataFrame:
    """
    임계값 sweep 결과를 DataFrame 으로 반환.
    예측: pred = 1 if iou < threshold else 0
    """
    thresholds = np.arange(thr_min, thr_max + 1e-9, thr_step)
    rows = []
    pos = (label == 1)
    neg = (label == 0)
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())

    for thr in thresholds:
        pred_pos = (iou < thr)
        tp = int((pred_pos & pos).sum())
        fp = int((pred_pos & neg).sum())
        fn = int((~pred_pos & pos).sum())
        tn = int((~pred_pos & neg).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        # 클래스 불균형 대비 balanced accuracy
        tpr = tp / n_pos if n_pos > 0 else 0.0
        tnr = tn / n_neg if n_neg > 0 else 0.0
        balanced_acc = 0.5 * (tpr + tnr)

        rows.append({
            'threshold': float(thr),
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis_path', required=True,
                    help='analysis CSV 폴더 (01_TuningFree_v2 --analysis 결과)')
    ap.add_argument('--gt_paths', type=str, required=True,
                    help='이벤트별 GT 폴더 매핑. 형식: "falldown=/p1,fire=/p2,smoke=/p3,smoking=/p4". '
                         '각 폴더는 프레임별 0/1 라벨 CSV 모음.')
    ap.add_argument('--output_path', required=True,
                    help='threshold sweep CSV / best_thresholds.json 저장 폴더')
    ap.add_argument('--thr_min', type=float, default=0.0)
    ap.add_argument('--thr_max', type=float, default=1.0)
    ap.add_argument('--thr_step', type=float, default=0.01)
    ap.add_argument('--metric', type=str, default='f1',
                    choices=['f1', 'accuracy', 'balanced_accuracy', 'precision', 'recall'],
                    help='최적 임계값 선택 기준 metric')
    args = ap.parse_args()

    gt_paths = parse_gt_paths(args.gt_paths)
    os.makedirs(args.output_path, exist_ok=True)

    print(f"[info] analysis_path : {args.analysis_path}")
    print(f"[info] output_path   : {args.output_path}")
    print(f"[info] events / GT   :")
    for ev, p in gt_paths.items():
        print(f"          {ev:>10s} <- {p}")
    print(f"[info] thr range     : [{args.thr_min}, {args.thr_max}] step={args.thr_step}")
    print(f"[info] optim metric  : {args.metric}")

    data = collect_pairs(args.analysis_path, gt_paths)
    if not data:
        print("[error] no overlapping events found between analysis and GT")
        sys.exit(1)

    summary = {}
    sweep_by_event = {}   # 이벤트별 sweep DataFrame (전역 집계용)
    for ev, d in data.items():
        iou = d['iou']
        label = d['label']
        n_pos = int((label == 1).sum())
        n_neg = int((label == 0).sum())
        print(f"\n=== Event: {ev} ===")
        print(f"  gt_path       : {d['gt_path']}")
        print(f"  files matched : {d['n_files']}  (missing GT: {d['missing_gt']})")
        print(f"  frames        : total={len(iou)}, pos={n_pos}, neg={n_neg}")
        if n_pos == 0:
            print(f"  [skip] no positive GT frames for '{ev}' — cannot optimize")
            summary[ev] = {'reason': 'no_positive_gt', 'gt_path': d['gt_path'],
                           'n_files': d['n_files'], 'missing_gt': d['missing_gt'],
                           'frames': int(len(iou)), 'n_pos': 0, 'n_neg': n_neg}
            continue

        sweep = sweep_thresholds(iou, label, args.thr_min, args.thr_max, args.thr_step)
        sweep_path = os.path.join(args.output_path, f"threshold_sweep_{ev}.csv")
        sweep.to_csv(sweep_path, index=False)
        sweep_by_event[ev] = sweep

        best_idx = sweep[args.metric].idxmax()
        best_row = sweep.loc[best_idx].to_dict()
        summary[ev] = {
            'gt_path': d['gt_path'],
            'n_files': d['n_files'],
            'missing_gt': d['missing_gt'],
            'frames': int(len(iou)),
            'n_pos': n_pos,
            'n_neg': n_neg,
            'metric': args.metric,
            'best_threshold': float(best_row['threshold']),
            'best_metric_value': float(best_row[args.metric]),
            'precision': float(best_row['precision']),
            'recall': float(best_row['recall']),
            'f1': float(best_row['f1']),
            'accuracy': float(best_row['accuracy']),
            'balanced_accuracy': float(best_row['balanced_accuracy']),
            'tp': int(best_row['tp']),
            'fp': int(best_row['fp']),
            'tn': int(best_row['tn']),
            'fn': int(best_row['fn']),
            'sweep_csv': os.path.basename(sweep_path),
        }
        print(f"  best threshold ({args.metric}): {best_row['threshold']:.4f}")
        print(f"    {args.metric}={best_row[args.metric]:.4f}  "
              f"P={best_row['precision']:.4f}  R={best_row['recall']:.4f}  "
              f"F1={best_row['f1']:.4f}  Acc={best_row['accuracy']:.4f}  "
              f"BAcc={best_row['balanced_accuracy']:.4f}")
        print(f"    TP={int(best_row['tp'])} FP={int(best_row['fp'])} "
              f"TN={int(best_row['tn'])} FN={int(best_row['fn'])}")
        print(f"  sweep saved -> {sweep_path}")

    # === 전체 카테고리 통합 (micro / macro) 최적 임계값 ===
    global_summary = None
    if sweep_by_event:
        events_in = sorted(sweep_by_event.keys())
        thresholds = sweep_by_event[events_in[0]]['threshold'].to_numpy()

        # micro: tp/fp/tn/fn pool 후 metric 재계산
        tp_sum = np.zeros_like(thresholds, dtype=np.int64)
        fp_sum = np.zeros_like(thresholds, dtype=np.int64)
        fn_sum = np.zeros_like(thresholds, dtype=np.int64)
        tn_sum = np.zeros_like(thresholds, dtype=np.int64)
        # macro: 이벤트별 metric 합 → 평균
        p_sum = np.zeros_like(thresholds, dtype=np.float64)
        r_sum = np.zeros_like(thresholds, dtype=np.float64)
        f1_sum = np.zeros_like(thresholds, dtype=np.float64)
        acc_sum = np.zeros_like(thresholds, dtype=np.float64)
        bacc_sum = np.zeros_like(thresholds, dtype=np.float64)

        for ev in events_in:
            s = sweep_by_event[ev]
            tp_sum += s['tp'].to_numpy(dtype=np.int64)
            fp_sum += s['fp'].to_numpy(dtype=np.int64)
            fn_sum += s['fn'].to_numpy(dtype=np.int64)
            tn_sum += s['tn'].to_numpy(dtype=np.int64)
            p_sum += s['precision'].to_numpy(dtype=np.float64)
            r_sum += s['recall'].to_numpy(dtype=np.float64)
            f1_sum += s['f1'].to_numpy(dtype=np.float64)
            acc_sum += s['accuracy'].to_numpy(dtype=np.float64)
            bacc_sum += s['balanced_accuracy'].to_numpy(dtype=np.float64)

        n_ev = len(events_in)
        with np.errstate(divide='ignore', invalid='ignore'):
            micro_p = np.where((tp_sum + fp_sum) > 0, tp_sum / (tp_sum + fp_sum), 0.0)
            micro_r = np.where((tp_sum + fn_sum) > 0, tp_sum / (tp_sum + fn_sum), 0.0)
            micro_f1 = np.where((micro_p + micro_r) > 0,
                                2 * micro_p * micro_r / (micro_p + micro_r), 0.0)
            total = tp_sum + fp_sum + tn_sum + fn_sum
            micro_acc = np.where(total > 0, (tp_sum + tn_sum) / total, 0.0)
            tpr = np.where((tp_sum + fn_sum) > 0, tp_sum / (tp_sum + fn_sum), 0.0)
            tnr = np.where((tn_sum + fp_sum) > 0, tn_sum / (tn_sum + fp_sum), 0.0)
            micro_bacc = 0.5 * (tpr + tnr)

        global_df = pd.DataFrame({
            'threshold': thresholds,
            'micro_tp': tp_sum, 'micro_fp': fp_sum,
            'micro_tn': tn_sum, 'micro_fn': fn_sum,
            'micro_precision': micro_p,
            'micro_recall': micro_r,
            'micro_f1': micro_f1,
            'micro_accuracy': micro_acc,
            'micro_balanced_accuracy': micro_bacc,
            'macro_precision': p_sum / n_ev,
            'macro_recall': r_sum / n_ev,
            'macro_f1': f1_sum / n_ev,
            'macro_accuracy': acc_sum / n_ev,
            'macro_balanced_accuracy': bacc_sum / n_ev,
        })
        global_path = os.path.join(args.output_path, 'threshold_sweep_global.csv')
        global_df.to_csv(global_path, index=False)

        def _pick_best(df, col):
            idx = df[col].idxmax()
            return df.loc[idx]

        micro_col = f"micro_{args.metric}"
        macro_col = f"macro_{args.metric}"
        b_micro = _pick_best(global_df, micro_col)
        b_macro = _pick_best(global_df, macro_col)

        global_summary = {
            'events_included': events_in,
            'metric': args.metric,
            'sweep_csv': os.path.basename(global_path),
            'micro': {
                'best_threshold': float(b_micro['threshold']),
                'precision': float(b_micro['micro_precision']),
                'recall': float(b_micro['micro_recall']),
                'f1': float(b_micro['micro_f1']),
                'accuracy': float(b_micro['micro_accuracy']),
                'balanced_accuracy': float(b_micro['micro_balanced_accuracy']),
                'tp': int(b_micro['micro_tp']), 'fp': int(b_micro['micro_fp']),
                'tn': int(b_micro['micro_tn']), 'fn': int(b_micro['micro_fn']),
            },
            'macro': {
                'best_threshold': float(b_macro['threshold']),
                'precision': float(b_macro['macro_precision']),
                'recall': float(b_macro['macro_recall']),
                'f1': float(b_macro['macro_f1']),
                'accuracy': float(b_macro['macro_accuracy']),
                'balanced_accuracy': float(b_macro['macro_balanced_accuracy']),
            },
        }

        print(f"\n=== GLOBAL (events={events_in}, metric={args.metric}) ===")
        print(f"  [micro] best thr = {b_micro['threshold']:.4f}  "
              f"P={b_micro['micro_precision']:.4f}  R={b_micro['micro_recall']:.4f}  "
              f"F1={b_micro['micro_f1']:.4f}  Acc={b_micro['micro_accuracy']:.4f}  "
              f"BAcc={b_micro['micro_balanced_accuracy']:.4f}")
        print(f"          TP={int(b_micro['micro_tp'])} FP={int(b_micro['micro_fp'])} "
              f"TN={int(b_micro['micro_tn'])} FN={int(b_micro['micro_fn'])}")
        print(f"  [macro] best thr = {b_macro['threshold']:.4f}  "
              f"P={b_macro['macro_precision']:.4f}  R={b_macro['macro_recall']:.4f}  "
              f"F1={b_macro['macro_f1']:.4f}  Acc={b_macro['macro_accuracy']:.4f}  "
              f"BAcc={b_macro['macro_balanced_accuracy']:.4f}")
        print(f"  global sweep -> {global_path}")

    best_path = os.path.join(args.output_path, 'best_thresholds.json')
    with open(best_path, 'w', encoding='utf-8') as f:
        json.dump({
            'analysis_path': args.analysis_path,
            'gt_paths': gt_paths,
            'thr_min': args.thr_min,
            'thr_max': args.thr_max,
            'thr_step': args.thr_step,
            'metric': args.metric,
            'per_event': summary,
            'global': global_summary,
        }, f, indent=4, ensure_ascii=False)
    print(f"\n[done] summary -> {best_path}")


if __name__ == '__main__':
    main()
