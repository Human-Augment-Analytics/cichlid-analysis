"""Production training, evaluation, and streaming verification CLI for OF span detection.

Supports ONLY the 4 causally calibrated pose-free circling span-detection models:
  1. `lgbm_hmm`          : Calibrated Multi-Scale LightGBM (`16s + 4s`) + 2-State Sticky HMM
  2. `bilstm_crf`        : Calibrated 2-Layer BiLSTM + Linear-Chain CRF (`5 Hz`)
  3. `actionformer_fused`: Calibrated Official ActionFormer (`models.actionformer.model`) + Quality Fusion
  4. `ensemble`          : Calibrated 3-Model Ensemble (`LGBM+HMM` + `BiLSTM+CRF` + `ActionFormer-fused`)

Usage (from repository root):
  # 7-Fold Leave-One-Video-Out across the 7 development videos (70 h):
  python -B models/optical-flow/train_eval_spans.py --mode lovo

  # Final 10-h holdout evaluation on 0028_vid (trained strictly on all 7 dev videos):
  python -B models/optical-flow/train_eval_spans.py --mode holdout
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from evaluation import metrics as repo_metrics  # noqa: E402
import flow  # noqa: E402
from multiscale_features import (  # noqa: E402
    OnlineTankCalibrator,
    build_frame_targets,
    build_multiscale_features,
    canonicalize_x_10hz,
    sample_10hz_lgbm_indices,
    select_local_4s_feature_indices,
)
from lgbm_hmm import (  # noqa: E402
    LogitCalibratorConfig,
    calibrate_stream_map,
    compute_fold_ref_q,
    decode_spans_10hz,
    fit_fold_10hz_lgbm_oof,
    hmm_smooth_10hz,
    predict_lgbm_10hz,
    prepare_video_kinematics,
    tune_span_decoder_oof,
)
from sequence_models import (  # noqa: E402
    af_train_model,
    af_val_split,
    apply_emission_calibrator_map,
    apply_shift_to_post_crf_10hz,
    apply_standardizer,
    build_af_samples_for_video,
    build_calibrated_af_model,
    compute_orbit_guarded_ref_q,
    decode_af_fixed_grid_proposals,
    extract_bilstm_crf_and_emit_10hz,
    fit_bilstm_crf,
    fit_standardizer,
    predict_bilstm_fixed_grid_10hz,
    proposals_to_spans_calibrated,
    sample_seq_windows_5hz,
    tune_af_calibrated_oof,
    tune_standalone_bilstm_oof,
)
from ensemble_detector import (  # noqa: E402
    StreamingEnsembleDetector,
    decode_calibrated_spans,
)


REPORT_TAUS = (10, 30, 50, 70)
MODEL_CHOICES = ('lgbm_hmm', 'bilstm_crf', 'actionformer_fused', 'ensemble')

VIDEO_ANNOTATIONS = {
    '0002_vid':       'circling_annotations_vid0002.csv',
    '0007_vid_day05': 'circling_annotations_vid0007-day5.csv',
    '0007_vid_day06': 'circling_annotations_vid0007-day6.csv',
    '0013_vid':       'circling_annotations_vid013.csv',
    '0018_vid':       'circling_annotations_vid0018.csv',
    '0028_vid':       'circling_annotations_vid0028.csv',
    '0031_vid':       'circling_annotations_vid0031.csv',
    '0037_vid':       'circling_annotations_vid0037.csv',
}

PAIRS_FILES = {
    '0002_vid':       '0002_vid_pairs.parquet',
    '0007_vid_day05': '0007_day05_vid_pairs.parquet',
    '0007_vid_day06': '0007_day06_vid_pairs.parquet',
    '0013_vid':       '0013_vid_pairs.parquet',
    '0018_vid':       '0018_vid_pairs.parquet',
    '0028_vid':       '0028_vid_pairs.parquet',
    '0031_vid':       '0031_vid_pairs.parquet',
    '0037_vid':       '0037_vid_pairs.parquet',
}

DEV_VIDEOS_7 = [
    '0002_vid',
    '0007_vid_day05',
    '0007_vid_day06',
    '0013_vid',
    '0018_vid',
    '0031_vid',
    '0037_vid',
]
HOLDOUT_VIDEO = '0028_vid'


# -----------------------------------------------------------------------------
# Dataset I/O, Evaluation & Offline Pose Error Taxonomy
# -----------------------------------------------------------------------------

def load_gt_events(csv_path: Path) -> list[dict]:
    ann = pd.read_csv(csv_path)
    ann.columns = [c.strip() for c in ann.columns]
    ann = ann.dropna(subset=['Start Frame', 'End Frame', 'Rotation direction']).reset_index(drop=True)
    ann['Start Frame'] = ann['Start Frame'].astype(int)
    ann['End Frame'] = ann['End Frame'].astype(int)
    ann = ann[ann['End Frame'] > ann['Start Frame']]
    gts = [
        dict(
            event_id=str(r.get('EventID', '')),
            start_frame=int(r['Start Frame']),
            end_frame=int(r['End Frame']),
            direction=str(r['Rotation direction']).strip(),
        )
        for _, r in ann.iterrows()
        if int(r['End Frame']) > int(r['Start Frame'])
    ]
    gts.sort(key=lambda g: (g['start_frame'], g['end_frame']))
    return gts


def evaluate_predictions(preds: list[dict], gts: list[dict], num_frames: int) -> dict:
    gt_inc = [(int(g['start_frame']), int(g['end_frame'])) for g in gts]
    pred_inc = [(int(p['start_frame']), int(p['end_frame'])) for p in preds]
    vid_res = repo_metrics.evaluate_video(gt_inc, pred_inc, int(num_frames))

    gt_ho = [(float(s), float(e + 1)) for s, e in gt_inc]
    pred_sc = [(float(p['start_frame']), float(p['end_frame'] + 1), float(p.get('score', 0.0)))
               for p in preds]
    ap_dict = repo_metrics.map_at_tiou(gt_ho, pred_sc, taus=REPORT_TAUS)

    tp50 = int(vid_res['tp@50'])
    n_pred = int(vid_res['pred_segments'])
    n_gt = int(vid_res['gt_segments'])
    prec50 = tp50 / n_pred if n_pred > 0 else 0.0
    rec50 = tp50 / n_gt if n_gt > 0 else 0.0

    dir_correct = 0
    dir_matched = 0
    if preds and gts:
        preds_ranked = sorted(preds, key=lambda p: -float(p.get('score', 0.0)))
        claimed = set()
        for p in preds_ranked:
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in claimed:
                    continue
                inter = max(0, min(p['end_frame'], g['end_frame']) -
                            max(p['start_frame'], g['start_frame']) + 1)
                union = ((p['end_frame'] - p['start_frame'] + 1) +
                         (g['end_frame'] - g['start_frame'] + 1) - inter)
                v = inter / union if union > 0 else 0.0
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= 0.5 and best_j >= 0:
                claimed.add(best_j)
                dir_matched += 1
                if p.get('direction') == gts[best_j].get('direction'):
                    dir_correct += 1
    dir_acc = dir_correct / dir_matched if dir_matched > 0 else float('nan')

    return dict(
        n_gt=n_gt,
        n_pred=n_pred,
        tp50=tp50,
        fp50=n_pred - tp50,
        fn50=n_gt - tp50,
        prec50=prec50,
        rec50=rec50,
        F1_10=float(vid_res['f1@10']),
        F1_25=float(vid_res['f1@25']),
        F1_50=float(vid_res['f1@50']),
        mAP=float(ap_dict['map_avg']),
        AP_10=float(ap_dict['map@10']),
        AP_30=float(ap_dict['map@30']),
        AP_50=float(ap_dict['map@50']),
        AP_70=float(ap_dict['map@70']),
        frame_f1=float(vid_res['frame_f1']),
        frame_prec=float(vid_res['frame_precision']),
        frame_rec=float(vid_res['frame_recall']),
        edit_score=float(vid_res['edit_score']),
        dir_matched=dir_matched,
        dir_correct=dir_correct,
        dir_acc_50=dir_acc,
    )


def write_prediction_csv(out_csv: Path, video_id: str, preds: list[dict]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        dict(
            VideoID=video_id,
            StartFrame=int(p['start_frame']),
            EndFrame=int(p['end_frame']),
            Direction=str(p.get('direction', 'CW')),
            Score=round(float(p.get('score', 0.0)), 6),
        )
        for p in sorted(preds, key=lambda x: (int(x['start_frame']), int(x['end_frame'])))
    ]
    pd.DataFrame(rows, columns=['VideoID', 'StartFrame', 'EndFrame', 'Direction', 'Score']).to_csv(
        out_csv, index=False
    )


def audit_predictions_vs_pairs(preds_by_vid: dict[str, list[dict]],
                               pairs_dir: Path,
                               ann_dir: Path,
                               videos: list[str],
                               model_label: str) -> tuple[dict, str]:
    """Offline post-hoc FP/FN audit per video against `pairs_raw/*.parquet` (diagnostic only)."""
    def _tiou(a_s: int, a_e: int, b_s: int, b_e: int) -> float:
        inter = max(0, min(a_e, b_e) - max(a_s, b_s) + 1)
        union = (a_e - a_s + 1) + (b_e - b_s + 1) - inter
        return inter / union if union > 0 else 0.0

    lines = [f'=== OFFLINE ERROR TAXONOMY ({model_label}) ===']
    per_vid = {}
    tot_fp = dict(partial_iou_0p1_0p5=0, close_pair_le180px=0, far_or_solo=0)
    tot_fn = dict(partial_iou_0p1_0p5=0, short_le5s=0, med_5_15s=0, long_gt15s=0)

    for vid in videos:
        gts = load_gt_events(ann_dir / VIDEO_ANNOTATIONS[vid])
        raw_p = preds_by_vid[vid]
        preds = [
            dict(start=int(p['start_frame']), end=int(p['end_frame']), score=float(p.get('score', 0.0)))
            for p in raw_p
        ]
        preds_sorted = sorted(preds, key=lambda x: -x['score'])
        df_pairs = pd.read_parquet(pairs_dir / PAIRS_FILES[vid], columns=['FrameNum', 'centroid_distance_px'])
        min_d = df_pairs.groupby('FrameNum')['centroid_distance_px'].min()

        claimed = set()
        v_fp = dict(partial_iou_0p1_0p5=0, close_pair_le180px=0, far_or_solo=0)
        for p in preds_sorted:
            ious = [_tiou(p['start'], p['end'], g['start_frame'], g['end_frame']) for g in gts]
            bj = int(np.argmax(ious)) if ious else -1
            bu = ious[bj] if bj >= 0 else 0.0
            if bu >= 0.50 and bj not in claimed:
                claimed.add(bj)
                continue
            if (max(ious) if ious else 0.0) >= 0.10:
                v_fp['partial_iou_0p1_0p5'] += 1
            else:
                sub = min_d.reindex(range(p['start'], p['end'] + 1)).dropna()
                if len(sub) >= 5 and float(sub.median()) <= 180.0:
                    v_fp['close_pair_le180px'] += 1
                else:
                    v_fp['far_or_solo'] += 1

        v_fn = dict(partial_iou_0p1_0p5=0, short_le5s=0, med_5_15s=0, long_gt15s=0)
        for j, g in enumerate(gts):
            if j in claimed:
                continue
            best_u = max((_tiou(p['start'], p['end'], g['start_frame'], g['end_frame']) for p in preds), default=0.0)
            dur_s = (g['end_frame'] - g['start_frame'] + 1) / 30.0
            if best_u >= 0.10:
                v_fn['partial_iou_0p1_0p5'] += 1
            elif dur_s <= 5.0:
                v_fn['short_le5s'] += 1
            elif dur_s <= 15.0:
                v_fn['med_5_15s'] += 1
            else:
                v_fn['long_gt15s'] += 1

        for k in tot_fp:
            tot_fp[k] += v_fp[k]
        for k in tot_fn:
            tot_fn[k] += v_fn[k]
        per_vid[vid] = dict(tp50=len(claimed), n_gt=len(gts), fp=v_fp, fn=v_fn)
        lines.append(f'  {vid:15s}: TP@50={len(claimed):3d}/{len(gts):3d} | FP={v_fp} | FN={v_fn}')

    lines.append(f'  TOTAL FP={tot_fp} | TOTAL FN={tot_fn}')
    return dict(per_video=per_vid, total_fp=tot_fp, total_fn=tot_fn), '\n'.join(lines) + '\n'


def load_video_dataset(features_dir: Path,
                       ann_dir: Path,
                       videos: list[str],
                       keep_raw_df: bool = False) -> tuple[dict[str, dict], list[str]]:
    """Load 30-fps Optical-Flow + MOG2 parquets and build canonical 10-Hz features in RAM."""
    paths = [features_dir / f'{v}.parquet' for v in videos]
    sig = flow.assert_consistent_extractions(paths)
    print(f'[span_detection] Verified consistent extraction across {len(videos)} video(s): {sig}', flush=True)

    records: dict[str, dict] = {}
    feat_names: list[str] = []

    for idx_v, (vid, p_flow) in enumerate(zip(videos, paths)):
        t_v = time.time()
        cal = json.loads(p_flow.with_suffix('.calibration.json').read_text())
        df_raw = pd.read_parquet(p_flow).drop(columns=['rel_activity', 'rel_fg_area'], errors='ignore')
        df_cal = OnlineTankCalibrator().process_df_chunk(df_raw)
        x_30, feat_names = build_multiscale_features(df_cal, fps=30.0, keep_nan_for_trees=True)

        frames_30 = df_cal['frame'].values.astype(np.int64)
        num_frames = int(cal.get('end_frame', int(frames_30[-1]) + 1))
        frames_10hz = frames_30[::3]
        x_10hz_tree = canonicalize_x_10hz(x_30[::3])
        x_10hz_clean = np.nan_to_num(x_10hz_tree, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        gts = load_gt_events(ann_dir / VIDEO_ANNOTATIONS[vid])
        y_10hz = build_frame_targets(frames_10hz, gts)['y_hard'].astype(np.int64)
        seed_idx = DEV_VIDEOS_7.index(vid) if vid in DEV_VIDEOS_7 else idx_v
        lgb_samp = sample_10hz_lgbm_indices(
            x_10hz_tree, frames_10hz, gts, feat_names,
            min_neg_rows=65000, neg_pos_mult=6.5, seed=42 + seed_idx,
        )
        ds = float(cal.get('downsample', 3.0))
        dir_act_thr = max(8.0, float(round(50.0 * ((2.0 / ds) ** 2))))

        rec = dict(
            video_id=vid,
            frames_10hz=frames_10hz,
            num_frames=num_frames,
            x_10hz_tree=x_10hz_tree,
            x_10hz_clean=x_10hz_clean,
            y_10hz=y_10hz,
            df_raw=df_raw if keep_raw_df else None,
            df_cal=df_cal,
            cal=cal,
            gts=gts,
            dir_act_thr=dir_act_thr,
            lgb_samp=lgb_samp,
        )
        rec['kin'] = prepare_video_kinematics(rec, feat_names)
        rec['kin']['df_flow'] = df_cal[['frame', 'rot_omega', 'activity']].copy()
        rec['df_cal'] = None
        del df_cal, x_30
        if not keep_raw_df:
            del df_raw
        records[vid] = rec
        print(
            f"  loaded {vid:15s} in {time.time()-t_v:4.1f}s | steps_10hz={len(frames_10hz):7,d} | "
            f"samp={len(lgb_samp['indices']):6,d}",
            flush=True,
        )
    return records, feat_names


def verify_streaming_parity_on_video(test_rec: dict,
                                     lgb16_bundle: dict,
                                     lgb4_bundle: dict,
                                     col_4s: np.ndarray,
                                     ref_q16: float,
                                     ref_q4: float,
                                     ref_qbl: float,
                                     bl_prior_shift: float,
                                     cal_gain: float,
                                     std_mean: np.ndarray,
                                     std_std: np.ndarray,
                                     bl_models: list,
                                     af_models: list,
                                     dec_cfg,
                                     feat_names: list[str],
                                     full_preds: list[dict],
                                     device: torch.device,
                                     chunk_sizes=(2000, 3000, 10000)) -> dict:
    """Verify `X = 2000, 3000, 10000` chunk streaming matches full-video predictions."""
    ev_full = evaluate_predictions(full_preds, test_rec['gts'], test_rec['num_frames'])
    out = dict(
        video_id=test_rec['video_id'],
        full=dict(
            n_pred=ev_full['n_pred'],
            F1_50=round(ev_full['F1_50'], 4),
            mAP=round(ev_full['mAP'], 4),
            frame_f1=round(ev_full['frame_f1'], 4),
        ),
        chunks={},
    )
    df_raw = test_rec['df_raw']
    n = len(df_raw)
    for cs in chunk_sizes:
        pipe = StreamingEnsembleDetector(
            lgb16_bundle=lgb16_bundle,
            lgb4_bundle=lgb4_bundle,
            col_4s=col_4s,
            cal16_cfg=LogitCalibratorConfig(ref_q=ref_q16, gain=cal_gain),
            cal4_cfg=LogitCalibratorConfig(ref_q=ref_q4, gain=cal_gain),
            calbl_cfg=LogitCalibratorConfig(ref_q=ref_qbl, gain=cal_gain),
            bl_prior_shift=bl_prior_shift,
            std_mean=std_mean,
            std_std=std_std,
            bl_models=bl_models,
            af_models=af_models,
            dec_cfg=dec_cfg,
            feat_names=feat_names,
            dir_act_thr=test_rec['dir_act_thr'],
            device=device,
            fps=30.0,
        )
        emitted: list[dict] = []
        pos = 0
        while pos < n:
            nxt = min(n, pos + cs)
            emitted.extend(pipe.push_chunk(df_raw.iloc[pos:nxt], flush=(nxt >= n)))
            pos = nxt
        ev_c = evaluate_predictions(emitted, test_rec['gts'], test_rec['num_frames'])
        out['chunks'][str(cs)] = dict(
            n_pred=ev_c['n_pred'],
            F1_50=round(ev_c['F1_50'], 4),
            mAP=round(ev_c['mAP'], 4),
            frame_f1=round(ev_c['frame_f1'], 4),
            abs_diff_F1_50=round(abs(ev_c['F1_50'] - ev_full['F1_50']), 5),
            abs_diff_frame_f1=round(abs(ev_c['frame_f1'] - ev_full['frame_f1']), 5),
        )
    return out


# -----------------------------------------------------------------------------
# Single-Fold / Holdout Executor for the 4 Calibrated Models
# -----------------------------------------------------------------------------

def run_split_models(fold_i: int,
                     train_vids: list[str],
                     test_vid: str,
                     records: dict[str, dict],
                     feat_names: list[str],
                     col_4s: np.ndarray,
                     selected_models: tuple[str, ...],
                     device: torch.device,
                     verify_streaming: bool = False) -> tuple[dict[str, dict], dict | None]:
    """Train on `train_vids` and evaluate requested calibrated models on `test_vid`."""
    all_vids = train_vids + [test_vid]
    train_recs = [records[v] for v in train_vids]
    test_rec = records[test_vid]
    kins_all = {v: records[v]['kin'] for v in all_vids}
    ra_all = {v: records[v]['kin']['ra_10'] for v in all_vids}
    gts_merged = {
        v: repo_metrics.merge([(int(g['start_frame']), int(g['end_frame'])) for g in records[v]['gts']])
        for v in all_vids
    }
    i_sg8 = feat_names.index('sg_dom_8p0s')

    need_lgb4 = ('lgbm_hmm' in selected_models) or ('ensemble' in selected_models)
    need_standalone_seq = ('bilstm_crf' in selected_models) or ('actionformer_fused' in selected_models)
    need_ensemble = ('ensemble' in selected_models)

    # 1. Base 16s Multi-Scale LightGBM (needed by all 4 models) + Local 4s LightGBM (if needed)
    t_lgb = time.time()
    lgb16_b = fit_fold_10hz_lgbm_oof(
        train_recs, feat_names, col_idx=None,
        boundary_mode='soft_ramp', k_frames=15, require_active_pos=False, seed=100 + fold_i
    )
    raw16_map = dict(lgb16_b['oof_10hz'])
    raw16_map[test_vid] = predict_lgbm_10hz(
        lgb16_b['models'], test_rec['x_10hz_tree'], prior_shift=lgb16_b['prior_shift']
    )

    lgb4_b = None
    cal16_ens = None
    cal4_ens = None
    ref_q16, ref_q4 = 0.0, 0.0
    shifts16: dict[str, float] = {}
    if need_lgb4:
        lgb4_b = fit_fold_10hz_lgbm_oof(
            train_recs, feat_names, col_idx=col_4s,
            boundary_mode='soft_ramp', k_frames=9, require_active_pos=True, seed=300 + fold_i
        )
        raw4_map = dict(lgb4_b['oof_10hz'])
        raw4_map[test_vid] = predict_lgbm_10hz(
            lgb4_b['models'], test_rec['x_10hz_tree'], prior_shift=lgb4_b['prior_shift'], col_idx=col_4s
        )
        ref_q16 = compute_fold_ref_q({v: raw16_map[v] for v in train_vids}, {v: ra_all[v] for v in train_vids})
        ref_q4 = compute_fold_ref_q({v: raw4_map[v] for v in train_vids}, {v: ra_all[v] for v in train_vids})
        cal16_ens, shifts16 = calibrate_stream_map(raw16_map, {v: records[v] for v in all_vids}, ref_q16, gain=2.0)
        cal4_ens, _ = calibrate_stream_map(raw4_map, {v: records[v] for v in all_vids}, ref_q4, gain=2.0)
    dt_lgb = round(time.time() - t_lgb, 1)

    split_out: dict[str, dict] = {}
    parity_report: dict | None = None

    # ---- Model 1: Calibrated LGBM+HMM (`lgbm_hmm`) ----
    if 'lgbm_hmm' in selected_models:
        assert cal16_ens is not None and cal4_ens is not None
        zero_m = {v: np.zeros_like(cal16_ens[v]) for v in all_vids}
        cfg_lgb, obj_lgb = tune_span_decoder_oof(
            train_vids, kins_all, gts_merged,
            cal16_ens, cal4_ens, zero_m, {v: [] for v in train_vids},
            weight_candidates=[(1.0, 0.0, 0.0), (0.75, 0.25, 0.0), (0.60, 0.40, 0.0)],
            use_af=False,
        )
        preds_lgb = decode_calibrated_spans(
            test_rec, cal16_ens[test_vid], cal4_ens[test_vid], zero_m[test_vid], [], cfg_lgb
        )
        split_out['lgbm_hmm'] = dict(
            preds=preds_lgb,
            metrics=evaluate_predictions(preds_lgb, test_rec['gts'], test_rec['num_frames']),
            info=dict(decoder_cfg=cfg_lgb.to_dict(), oof_obj=round(obj_lgb, 4),
                      ref_q16=round(ref_q16, 3), test_shift16=shifts16[test_vid], elapsed_s=dt_lgb),
        )

    # ---- Models 2 & 3: Standalone Calibrated `BiLSTM+CRF` and `ActionFormer-fused` ----
    if need_standalone_seq:
        sub_recs = {v: records[v] for v in all_vids}
        ref_q_lgb = compute_orbit_guarded_ref_q({v: raw16_map[v] for v in train_vids}, sub_recs, i_sg8)
        cal_lgb_seq, sh_lgb_arr, end_sh_lgb = apply_emission_calibrator_map(
            raw16_map, sub_recs, i_sg8, ref_q_lgb, gain=1.80
        )
        aug_10_s = {}
        for v in all_vids:
            cl = np.clip(cal_lgb_seq[v], -12.0, 12.0).astype(np.float32)
            cp = (1.0 / (1.0 + np.exp(-cl))).astype(np.float32)
            aug_10_s[v] = np.column_stack([records[v]['x_10hz_clean'], cl, cp]).astype(np.float32)
        s_mean, s_std = fit_standardizer([aug_10_s[v] for v in train_vids])
        norm_5_s = {v: apply_standardizer(aug_10_s[v], s_mean, s_std)[::2] for v in all_vids}
        y_5_s = {v: records[v]['y_10hz'][::2] for v in all_vids}
        in_dim_s = norm_5_s[test_vid].shape[1]

        ordered_tr = sorted(train_recs, key=lambda r: int(r['y_10hz'].sum()))
        groups_s = [ordered_tr[g::2] for g in range(2)]

        if 'bilstm_crf' in selected_models:
            t_bl = time.time()
            bl_models_s = []
            raw_crf_map: dict[str, np.ndarray] = {}
            raw_emit_map: dict[str, np.ndarray] = {}
            for g_idx in range(2):
                v_recs = groups_s[g_idx]
                f_recs = [r for k in range(2) if k != g_idx for r in groups_s[k]]
                fit_w, val_w = [], []
                for r in f_recs:
                    vid = r['video_id']
                    fit_w.extend(sample_seq_windows_5hz(
                        norm_5_s[vid], y_5_s[vid], cal_lgb_seq[vid][::2], win_len=300, seed=200 + fold_i * 7 + g_idx
                    ))
                for r in v_recs:
                    vid = r['video_id']
                    val_w.extend(sample_seq_windows_5hz(
                        norm_5_s[vid], y_5_s[vid], cal_lgb_seq[vid][::2], win_len=300, seed=300 + fold_i * 7 + g_idx
                    ))
                mdl_bl = fit_bilstm_crf(fit_w, val_w, in_dim=in_dim_s, device=device, seed=42 + g_idx)
                bl_models_s.append(mdl_bl)
                for vr in v_recs:
                    vid = vr['video_id']
                    raw_crf_map[vid], raw_emit_map[vid] = extract_bilstm_crf_and_emit_10hz(
                        [mdl_bl], norm_5_s[vid], len(vr['frames_10hz']), device=device
                    )
            raw_crf_map[test_vid], raw_emit_map[test_vid] = extract_bilstm_crf_and_emit_10hz(
                bl_models_s, norm_5_s[test_vid], len(test_rec['frames_10hz']), device=device
            )
            ref_q_emit = compute_orbit_guarded_ref_q({v: raw_emit_map[v] for v in train_vids}, sub_recs, i_sg8)
            _, sh_emit_arr, end_sh_emit = apply_emission_calibrator_map(
                raw_emit_map, sub_recs, i_sg8, ref_q_emit, gain=1.80
            )
            bl_cfg, bl_sh_scale, bl_obj = tune_standalone_bilstm_oof(
                train_vids, kins_all, gts_merged, raw_crf_map, sh_emit_arr
            )
            crf_cal_test = apply_shift_to_post_crf_10hz(
                raw_crf_map[test_vid], sh_emit_arr[test_vid], kins_all[test_vid], shift_scale=bl_sh_scale
            )
            bl_probs = hmm_smooth_10hz(
                crf_cal_test, logit_bias=bl_cfg.logit_bias, emit_scale=bl_cfg.emit_scale, switch_cost=bl_cfg.switch_cost
            )
            preds_bl = decode_spans_10hz(bl_probs, crf_cal_test, [], test_rec['kin'], bl_cfg)
            split_out['bilstm_crf'] = dict(
                preds=preds_bl,
                metrics=evaluate_predictions(preds_bl, test_rec['gts'], test_rec['num_frames']),
                info=dict(decoder_cfg=bl_cfg.to_dict(), shift_scale=bl_sh_scale, oof_obj=round(bl_obj, 4),
                          ref_q_emit=round(ref_q_emit, 3), test_shift_emit=end_sh_emit[test_vid],
                          elapsed_s=round(time.time() - t_bl, 1)),
            )
            del bl_models_s

        if 'actionformer_fused' in selected_models:
            t_af = time.time()
            af_models_s = []
            af_oof_s: dict[str, list] = {}
            for g_idx in range(2):
                v_recs = groups_s[g_idx]
                f_recs = [r for k in range(2) if k != g_idx for r in groups_s[k]]
                af_samps = []
                for r in f_recs:
                    vid = r['video_id']
                    af_samps.extend(build_af_samples_for_video(
                        vid, norm_5_s[vid], r['gts'], cal_lgb_seq[vid][::2], seed=500 + fold_i * 7 + g_idx
                    ))
                fit_s, val_s = af_val_split(af_samps, fraction=0.18, seed=42 + g_idx)
                mdl_af = build_calibrated_af_model(in_dim_s)
                af_train_model(mdl_af, fit_s, device, seed=42 + g_idx, validation_samples=val_s)
                af_models_s.append(mdl_af)
                for vr in v_recs:
                    vid = vr['video_id']
                    af_oof_s[vid] = decode_af_fixed_grid_proposals(
                        [mdl_af], norm_5_s[vid], ra_all[vid][::2], vr['num_frames'], device=device
                    )
            af_test_s = decode_af_fixed_grid_proposals(
                af_models_s, norm_5_s[test_vid], ra_all[test_vid][::2], test_rec['num_frames'], device=device
            )
            qprobs_10 = {
                v: hmm_smooth_10hz(cal_lgb_seq[v], logit_bias=-0.4, emit_scale=0.35, switch_cost=5.5)
                for v in all_vids
            }
            af_cfg, af_obj = tune_af_calibrated_oof(
                train_vids, kins_all, gts_merged, af_oof_s,
                oof_qprobs_10={v: qprobs_10[v] for v in train_vids},
                oof_shifts_10={v: sh_lgb_arr[v] for v in train_vids},
            )
            preds_af = proposals_to_spans_calibrated(
                af_test_s, test_rec['kin'],
                min_score=af_cfg['min_score'], min_seconds=af_cfg['min_seconds'],
                merge_seconds=af_cfg['merge_seconds'],
                quality_probs_10hz=qprobs_10[test_vid],
                shift_10hz=sh_lgb_arr[test_vid],
                af_shift_scale=af_cfg['af_shift_scale'],
                fusion_alpha=af_cfg['fusion_alpha'],
            )
            split_out['actionformer_fused'] = dict(
                preds=preds_af,
                metrics=evaluate_predictions(preds_af, test_rec['gts'], test_rec['num_frames']),
                info=dict(cfg=af_cfg, oof_obj=round(af_obj, 4),
                          test_shift_lgb=end_sh_lgb[test_vid], n_props=len(af_test_s),
                          elapsed_s=round(time.time() - t_af, 1)),
            )
            del af_models_s

    # ---- Model 4: Calibrated 3-Model `Ensemble` (`ensemble`) ----
    if need_ensemble:
        assert cal16_ens is not None and cal4_ens is not None and lgb4_b is not None
        t_ens = time.time()
        aug_10_e = {}
        for v in all_vids:
            c16, c4 = cal16_ens[v], cal4_ens[v]
            p16 = (1.0 / (1.0 + np.exp(-np.clip(c16, -12.0, 12.0)))).astype(np.float32)
            p4 = (1.0 / (1.0 + np.exp(-np.clip(c4, -12.0, 12.0)))).astype(np.float32)
            aug_10_e[v] = np.column_stack([records[v]['x_10hz_clean'], c16, p16, c4, p4]).astype(np.float32)

        e_mean, e_std = fit_standardizer([aug_10_e[v] for v in train_vids])
        norm_5_e = {v: apply_standardizer(aug_10_e[v], e_mean, e_std)[::2] for v in all_vids}
        y_5_e = {v: records[v]['y_10hz'][::2] for v in all_vids}
        in_dim_e = norm_5_e[test_vid].shape[1]

        ordered_tr = sorted(train_recs, key=lambda r: int(r['y_10hz'].sum()))
        groups_e = [ordered_tr[g::2] for g in range(2)]

        tot_5_steps = sum(len(y_5_e[v]) for v in train_vids)
        tot_5_pos = sum(int(y_5_e[v].sum()) for v in train_vids)
        pi_real_5 = float(np.clip(tot_5_pos / max(1.0, float(tot_5_steps)), 1e-4, 0.5))

        bl_models_e = []
        raw_bl_e: dict[str, np.ndarray] = {}
        samp_y_cnt, samp_pos_cnt = 0, 0
        splits_e = []
        for g_idx in range(2):
            v_recs = groups_e[g_idx]
            f_recs = [r for k in range(2) if k != g_idx for r in groups_e[k]]
            fit_w, val_w = [], []
            for r in f_recs:
                vid = r['video_id']
                fit_w.extend(sample_seq_windows_5hz(
                    norm_5_e[vid], y_5_e[vid], cal16_ens[vid][::2], win_len=300, seed=200 + fold_i * 7 + g_idx
                ))
            for r in v_recs:
                vid = r['video_id']
                val_w.extend(sample_seq_windows_5hz(
                    norm_5_e[vid], y_5_e[vid], cal16_ens[vid][::2], win_len=300, seed=300 + fold_i * 7 + g_idx
                ))
            for _, yw in fit_w:
                samp_y_cnt += len(yw)
                samp_pos_cnt += int((yw > 0).sum())
            splits_e.append((v_recs, fit_w, val_w))

        pi_train_bl = float(np.clip(samp_pos_cnt / max(1.0, float(samp_y_cnt)), 1e-4, 0.9))
        bl_prior_shift = float(np.log(pi_real_5 / (1.0 - pi_real_5)) - np.log(pi_train_bl / (1.0 - pi_train_bl)))

        for g_idx, (v_recs, fit_w, val_w) in enumerate(splits_e):
            mdl_bl = fit_bilstm_crf(fit_w, val_w, in_dim=in_dim_e, device=device, seed=42 + g_idx)
            bl_models_e.append(mdl_bl)
            for vr in v_recs:
                vid = vr['video_id']
                raw_bl_e[vid] = predict_bilstm_fixed_grid_10hz(
                    [mdl_bl], norm_5_e[vid], len(vr['frames_10hz']), device=device, prior_shift=bl_prior_shift
                )
        raw_bl_e[test_vid] = predict_bilstm_fixed_grid_10hz(
            bl_models_e, norm_5_e[test_vid], len(test_rec['frames_10hz']), device=device, prior_shift=bl_prior_shift
        )
        ref_qbl = compute_fold_ref_q({v: raw_bl_e[v] for v in train_vids}, {v: ra_all[v] for v in train_vids})
        cal_bl_e, shifts_bl = calibrate_stream_map(raw_bl_e, {v: records[v] for v in all_vids}, ref_qbl, gain=2.0)

        af_models_e = []
        af_oof_e: dict[str, list] = {}
        for g_idx in range(2):
            v_recs = groups_e[g_idx]
            f_recs = [r for k in range(2) if k != g_idx for r in groups_e[k]]
            af_samps = []
            for r in f_recs:
                vid = r['video_id']
                af_samps.extend(build_af_samples_for_video(
                    vid, norm_5_e[vid], r['gts'], cal16_ens[vid][::2], seed=500 + fold_i * 7 + g_idx
                ))
            fit_s, val_s = af_val_split(af_samps, fraction=0.18, seed=42 + g_idx)
            mdl_af = build_calibrated_af_model(in_dim_e)
            af_train_model(mdl_af, fit_s, device, seed=42 + g_idx, validation_samples=val_s)
            af_models_e.append(mdl_af)
            for vr in v_recs:
                vid = vr['video_id']
                af_oof_e[vid] = decode_af_fixed_grid_proposals(
                    [mdl_af], norm_5_e[vid], ra_all[vid][::2], vr['num_frames'], device=device
                )
        af_test_e = decode_af_fixed_grid_proposals(
            af_models_e, norm_5_e[test_vid], ra_all[test_vid][::2], test_rec['num_frames'], device=device
        )

        cfg_ens, obj_ens = tune_span_decoder_oof(
            train_vids, kins_all, gts_merged,
            cal16_ens, cal4_ens, cal_bl_e, af_oof_e,
            weight_candidates=[
                (0.70, 0.15, 0.15),
                (0.55, 0.15, 0.30),
                (0.45, 0.20, 0.35),
                (0.35, 0.15, 0.50),
            ],
            use_af=True,
        )
        preds_ens = decode_calibrated_spans(
            test_rec, cal16_ens[test_vid], cal4_ens[test_vid], cal_bl_e[test_vid], af_test_e, cfg_ens
        )
        split_out['ensemble'] = dict(
            preds=preds_ens,
            metrics=evaluate_predictions(preds_ens, test_rec['gts'], test_rec['num_frames']),
            info=dict(decoder_cfg=cfg_ens.to_dict(), oof_obj=round(obj_ens, 4),
                      ref_q16=round(ref_q16, 3), ref_q4=round(ref_q4, 3), ref_qbl=round(ref_qbl, 3),
                      test_shift16=shifts16[test_vid], test_shift_bl=shifts_bl[test_vid],
                      n_af_props=len(af_test_e), elapsed_s=round(time.time() - t_ens, 1)),
        )

        if verify_streaming and test_vid in ('0002_vid', '0031_vid'):
            parity_report = verify_streaming_parity_on_video(
                test_rec=test_rec,
                lgb16_bundle=lgb16_b,
                lgb4_bundle=lgb4_b,
                col_4s=col_4s,
                ref_q16=ref_q16,
                ref_q4=ref_q4,
                ref_qbl=ref_qbl,
                bl_prior_shift=bl_prior_shift,
                cal_gain=2.0,
                std_mean=e_mean,
                std_std=e_std,
                bl_models=bl_models_e,
                af_models=af_models_e,
                dec_cfg=cfg_ens,
                feat_names=feat_names,
                full_preds=preds_ens,
                device=device,
            )

        del bl_models_e, af_models_e

    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return split_out, parity_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('lovo', 'holdout'), default='lovo',
                    help='lovo: 7-fold leave-one-video-out on dev set; holdout: train on 7 dev, test on 0028_vid.')
    ap.add_argument('--models', nargs='+', choices=MODEL_CHOICES, default=list(MODEL_CHOICES),
                    help='Subset of the 4 calibrated models to run.')
    ap.add_argument('--features-dir', type=Path,
                    default=REPO_ROOT / 'outputs/optical-flow/features')
    ap.add_argument('--ann-dir', type=Path,
                    default=REPO_ROOT / 'ground_truth_annotations/finalized_annotations')
    ap.add_argument('--pairs-dir', type=Path,
                    default=REPO_ROOT / 'ground_truth_annotations/data/pairs_raw')
    ap.add_argument('--out-dir', type=Path,
                    default=REPO_ROOT / 'outputs/optical-flow/span_detection')
    ap.add_argument('--verify-streaming', action='store_true',
                    help='Verify X=2000, 3000, 10000 streaming parity on 0002_vid & 0031_vid.')
    ap.add_argument('--no-save', action='store_true',
                    help='Print metrics & error audit without writing output files.')
    args = ap.parse_args()

    t0 = time.time()
    selected_models = tuple(dict.fromkeys(args.models))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[span_detection] mode={args.mode} | models={selected_models} | device={device}', flush=True)

    videos_to_load = list(DEV_VIDEOS_7) if args.mode == 'lovo' else (list(DEV_VIDEOS_7) + [HOLDOUT_VIDEO])
    records, feat_names = load_video_dataset(
        args.features_dir, args.ann_dir, videos_to_load, keep_raw_df=args.verify_streaming
    )
    col_4s = select_local_4s_feature_indices(feat_names)

    if args.mode == 'lovo':
        splits = [(i, [v for v in DEV_VIDEOS_7 if v != tv], tv) for i, tv in enumerate(DEV_VIDEOS_7)]
        eval_vids = list(DEV_VIDEOS_7)
    else:
        splits = [(7, list(DEV_VIDEOS_7), HOLDOUT_VIDEO)]
        eval_vids = [HOLDOUT_VIDEO]

    all_results: dict[str, dict[str, dict]] = {m: {} for m in selected_models}
    preds_by_model: dict[str, dict[str, list[dict]]] = {m: {} for m in selected_models}
    parity_reports: list[dict] = []

    for fold_i, train_vids, test_vid in splits:
        t_s = time.time()
        split_out, pr = run_split_models(
            fold_i=fold_i,
            train_vids=train_vids,
            test_vid=test_vid,
            records=records,
            feat_names=feat_names,
            col_4s=col_4s,
            selected_models=selected_models,
            device=device,
            verify_streaming=args.verify_streaming,
        )
        if pr is not None:
            parity_reports.append(pr)

        print(f'\n[split test={test_vid} ({time.time()-t_s:.1f}s)]', flush=True)
        for m_name in selected_models:
            res = split_out[m_name]
            ev = res['metrics']
            all_results[m_name][test_vid] = dict(metrics=ev, info=res['info'])
            preds_by_model[m_name][test_vid] = res['preds']
            if not args.no_save and args.mode == 'lovo':
                write_prediction_csv(
                    args.out_dir / 'predictions' / m_name / f'{test_vid}.csv', test_vid, res['preds']
                )
            print(
                f"  {m_name:20s}: mAP={ev['mAP']:.3f}, F1@10={ev['F1_10']:.3f}, F1@50={ev['F1_50']:.3f} "
                f"(TP={ev['tp50']}/{ev['n_gt']}, Pred={ev['n_pred']}), FrmF1={ev['frame_f1']:.3f}, Dir50={ev['dir_acc_50']:.3f}",
                flush=True,
            )

    print('\n=== SUMMARY ===', flush=True)
    for m_name in selected_models:
        ms = [all_results[m_name][v]['metrics'] for v in eval_vids]
        d_vals = [m['dir_acc_50'] for m in ms if not np.isnan(m['dir_acc_50'])]
        print(
            f"  {m_name:20s}: mAP={np.mean([m['mAP'] for m in ms]):.3f} "
            f"(AP10={np.mean([m['AP_10'] for m in ms]):.3f}, AP30={np.mean([m['AP_30'] for m in ms]):.3f}, "
            f"AP50={np.mean([m['AP_50'] for m in ms]):.3f}, AP70={np.mean([m['AP_70'] for m in ms]):.3f}) | "
            f"F1@10={np.mean([m['F1_10'] for m in ms]):.3f}, F1@25={np.mean([m['F1_25'] for m in ms]):.3f}, "
            f"F1@50={np.mean([m['F1_50'] for m in ms]):.3f} "
            f"(Prec={np.mean([m['prec50'] for m in ms]):.3f}, Rec={np.mean([m['rec50'] for m in ms]):.3f}) | "
            f"FrmF1={np.mean([m['frame_f1'] for m in ms]):.3f} | Edit={np.mean([m['edit_score'] for m in ms]):.3f} | "
            f"Dir50={(np.mean(d_vals) if d_vals else float('nan')):.3f}",
            flush=True,
        )
        err_dict, err_txt = audit_predictions_vs_pairs(
            preds_by_model[m_name], args.pairs_dir, args.ann_dir, eval_vids, m_name
        )
        all_results[m_name]['error_taxonomy'] = err_dict
        print(err_txt, flush=True)

    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_tag = 'lovo' if args.mode == 'lovo' else 'holdout_0028'
        rows = [
            dict(model=m_name, video_id=v, **all_results[m_name][v]['metrics'])
            for m_name in selected_models for v in eval_vids
        ]
        pd.DataFrame(rows).to_csv(args.out_dir / f'{out_tag}_metrics.csv', index=False)
        if parity_reports:
            (args.out_dir / 'streaming_parity.json').write_text(json.dumps(parity_reports, indent=2) + '\n')

    print(f'Completed in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
