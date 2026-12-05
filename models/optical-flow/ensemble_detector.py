"""Calibrated 3-Model Ensemble & Bounded-Memory Real-Time Streaming Detector.

Combines the three calibrated pose-free circling localizers:
  1. Calibrated Multi-Scale `LightGBM + HMM` (`16s` + `4s` boosters)
  2. Calibrated `BiLSTM + CRF` (`5 Hz` sliding-grid linear-chain CRF)
  3. Calibrated `ActionFormer-fused` (`LocPointTransformer` from `models.actionformer.model`)

`StreamingEnsembleDetector` processes incoming raw 30-fps Optical-Flow + MOG2 chunks
of arbitrary size (`X = 2000, 3000, 10000` frames) in bounded `O(1)` RAM with exact
span-level parity against whole-video execution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from models.actionformer.model import (
    infer_windows as af_infer_windows,
    suppress_cross_window_duplicates as af_suppress_nms,
)
from multiscale_features import (
    StreamingMultiscaleFeatureBuffer,
    canonicalize_x_10hz,
)
from lgbm_hmm import (
    LogitCalibratorConfig,
    OnlineActiveLogitCalibrator,
    SpanDecoderConfig,
    decode_spans_10hz,
    hmm_smooth_10hz,
    predict_lgbm_10hz,
)
from sequence_models import (
    AF_INFER_STRIDE_5HZ,
    AF_INFER_WIN_5HZ,
    AF_RAW_STRIDE,
    BL_CORE_5HZ,
    BL_HALO_5HZ,
    BiLSTMCRF,
    _crf_fb_batch,
    _wbf_1d_ensemble,
    apply_standardizer,
)


def decode_calibrated_spans(test_rec: dict,
                            cal16_test: np.ndarray,
                            cal4_test: np.ndarray,
                            calbl_test: np.ndarray,
                            af_test_props: list,
                            cfg: SpanDecoderConfig) -> list[dict]:
    """Decode full-video spans for calibrated `LGBM+HMM` (`w_bilstm=0, use_af=False`) or `Ensemble`."""
    blended = (
        cfg.w_lgb16 * cal16_test
        + cfg.w_lgb4 * cal4_test
        + cfg.w_bilstm * calbl_test
    ).astype(np.float32)
    probs_10 = hmm_smooth_10hz(
        blended, logit_bias=cfg.logit_bias, emit_scale=cfg.emit_scale, switch_cost=cfg.switch_cost
    )
    loc_src = (
        (0.60 * cal4_test + 0.40 * calbl_test).astype(np.float32)
        if cfg.w_bilstm > 0.0 else cal4_test
    )
    return decode_spans_10hz(
        probs_10, loc_src, af_test_props if cfg.use_af else [], test_rec['kin'], cfg
    )


class StreamingEnsembleDetector:
    """Bounded-memory `O(1)` real-time chunked (`X = 2000, 3000, 10000`) 3-model detector.

    Maintains compact sliding ring buffers aligned to fixed global ticks:
      - `OnlineTankCalibrator` (300-frame ticks)
      - `StreamingMultiscaleFeatureBuffer` (260-frame halo)
      - `OnlineActiveLogitCalibrator` (100-step 10-Hz = 300-frame ticks)
      - `BiLSTMCRF` (200-step 5-Hz core blocks + 50-step halo)
      - `ActionFormer` (1536-step 5-Hz windows at stride 1024)
      - `hmm_smooth_10hz` (3000-step 10-Hz blocks + 150-step halo)
    guaranteeing exact parity between chunked streaming and full-video batch execution.
    """

    def __init__(self,
                 lgb16_bundle: dict,
                 lgb4_bundle: dict,
                 col_4s: np.ndarray,
                 cal16_cfg: LogitCalibratorConfig,
                 cal4_cfg: LogitCalibratorConfig,
                 calbl_cfg: LogitCalibratorConfig,
                 bl_prior_shift: float,
                 std_mean: np.ndarray,
                 std_std: np.ndarray,
                 bl_models: list[BiLSTMCRF],
                 af_models: list,
                 dec_cfg: SpanDecoderConfig,
                 feat_names: list[str],
                 dir_act_thr: float,
                 device: torch.device,
                 fps: float = 30.0):
        self.lgb16 = lgb16_bundle
        self.lgb4 = lgb4_bundle
        self.col_4s = col_4s
        self.cal16 = OnlineActiveLogitCalibrator(cal16_cfg)
        self.cal4 = OnlineActiveLogitCalibrator(cal4_cfg)
        self.calbl = OnlineActiveLogitCalibrator(calbl_cfg)
        self.bl_prior_shift = float(bl_prior_shift)
        self.std_mean = std_mean
        self.std_std = std_std
        self.bl_models = bl_models
        self.af_models = af_models
        self.cfg = dec_cfg
        self.feat_names = feat_names
        self.dir_act_thr = float(dir_act_thr)
        self.device = device
        self.fps = float(fps)

        self.i_ra = feat_names.index('rel_act')
        self.i_af4 = feat_names.index('actf_4p0s')
        self.i_sgd2 = feat_names.index('sg_dom_2p0s')
        self.i_sgd4 = feat_names.index('sg_dom_4p0s')
        self.i_sgg4 = feat_names.index('sg_glob_4p0s')
        self.i_plb4 = feat_names.index('pause_locked_bridge_4s')

        self.feat_stream = StreamingMultiscaleFeatureBuffer(fps=fps, keep_nan_for_trees=True)

        self.global_30_seen = 0
        self.global_10_seen = 0

        self.base_30 = 0
        self.f30_b = np.zeros(0, dtype=np.int64)
        self.om30_b = np.zeros(0, dtype=np.float64)
        self.act30_b = np.zeros(0, dtype=np.float64)
        self.cx30_b = np.zeros(0, dtype=np.float64)
        self.cy30_b = np.zeros(0, dtype=np.float64)
        self.len30_b = np.zeros(0, dtype=np.float64)

        self.base_5 = 0
        self.norm5_b: np.ndarray | None = None
        self.ra5_b = np.zeros(0, dtype=np.float32)
        self.bl_next_core_5 = 0
        self.bl5_b = np.zeros(0, dtype=np.float32)
        self.bl5_base = 0
        self.af_next_win_idx = 0
        self.af_per_model_raw: list[list[tuple[tuple[float, float], float]]] = [
            [] for _ in range(len(af_models))
        ]

        self.base_10 = 0
        self.c16_b = np.zeros(0, dtype=np.float32)
        self.c4_b = np.zeros(0, dtype=np.float32)
        self.ra10_b = np.zeros(0, dtype=np.float32)
        self.af4_10_b = np.zeros(0, dtype=np.float32)
        self.sg2_10_b = np.zeros(0, dtype=np.float32)
        self.sg4_10_b = np.zeros(0, dtype=np.float32)
        self.plb4_10_b = np.zeros(0, dtype=np.float32)

        self.calbl_done_global_10 = 0
        self.cbl_b = np.zeros(0, dtype=np.float32)

        self.hmm_next_core_10 = 0
        self.probs10_b = np.zeros(0, dtype=np.float32)

        self.last_emitted_end_frame = -1

    def _trim_buffers(self, safe_keep_30: int) -> None:
        """Trim finalized prefixes so all buffers remain bounded `O(1)` in RAM."""
        need_bl_5 = max(0, self.bl_next_core_5 - BL_HALO_5HZ)
        if self.cfg.use_af and self.af_models:
            need_af_5 = max(0, self.af_next_win_idx * AF_INFER_STRIDE_5HZ - 16)
            min_5 = min(need_bl_5, need_af_5)
        else:
            min_5 = need_bl_5
        cut_5 = min_5 - self.base_5
        if cut_5 >= 512 and self.norm5_b is not None and cut_5 < len(self.norm5_b):
            self.norm5_b = self.norm5_b[cut_5:].copy()
            self.ra5_b = self.ra5_b[cut_5:].copy()
            self.base_5 += cut_5

        keep_bl5 = max(0, (self.calbl_done_global_10 // 2) - 4)
        cut_bl5 = keep_bl5 - self.bl5_base
        if cut_bl5 >= 512 and cut_bl5 < len(self.bl5_b):
            self.bl5_b = self.bl5_b[cut_bl5:].copy()
            self.bl5_base += cut_bl5

        need_hmm_10 = max(0, self.hmm_next_core_10 - 160)
        safe_keep_10 = max(0, (safe_keep_30 // 3) - 60)
        target_10 = min(need_hmm_10, safe_keep_10, len(self.probs10_b) + self.base_10)
        cut_10 = target_10 - self.base_10
        if cut_10 >= 1000:
            cut_30 = cut_10 * 3
            if cut_30 < len(self.f30_b) and cut_10 < len(self.cbl_b) and cut_10 < len(self.probs10_b):
                self.f30_b = self.f30_b[cut_30:].copy()
                self.om30_b = self.om30_b[cut_30:].copy()
                self.act30_b = self.act30_b[cut_30:].copy()
                self.cx30_b = self.cx30_b[cut_30:].copy()
                self.cy30_b = self.cy30_b[cut_30:].copy()
                self.len30_b = self.len30_b[cut_30:].copy()
                self.base_30 += cut_30

                self.c16_b = self.c16_b[cut_10:].copy()
                self.c4_b = self.c4_b[cut_10:].copy()
                self.ra10_b = self.ra10_b[cut_10:].copy()
                self.af4_10_b = self.af4_10_b[cut_10:].copy()
                self.sg2_10_b = self.sg2_10_b[cut_10:].copy()
                self.sg4_10_b = self.sg4_10_b[cut_10:].copy()
                self.plb4_10_b = self.plb4_10_b[cut_10:].copy()
                self.cbl_b = self.cbl_b[cut_10:].copy()
                self.probs10_b = self.probs10_b[cut_10:].copy()
                self.base_10 += cut_10

    def push_chunk(self, df_raw_chunk: pd.DataFrame, flush: bool = False) -> list[dict]:
        df_r, x_r, _ = self.feat_stream.push_chunk(df_raw_chunk, flush=flush)
        if len(df_r) > 0:
            self.f30_b = np.concatenate([self.f30_b, df_r['frame'].values.astype(np.int64)])
            self.om30_b = np.concatenate([self.om30_b, df_r['rot_omega'].values.astype(np.float64)])
            self.act30_b = np.concatenate([self.act30_b, df_r['activity'].values.astype(np.float64)])
            self.cx30_b = np.concatenate([self.cx30_b, df_r['cx'].values.astype(np.float64)])
            self.cy30_b = np.concatenate([self.cy30_b, df_r['cy'].values.astype(np.float64)])
            self.len30_b = np.concatenate([
                self.len30_b,
                np.sqrt(np.maximum(df_r['online_act_scale'].values.astype(np.float64), 12.0)),
            ])

            g_idx_30 = np.arange(self.global_30_seen, self.global_30_seen + len(df_r), dtype=np.int64)
            tap = (g_idx_30 % 3) == 0
            self.global_30_seen += len(df_r)

            if np.any(tap):
                x10_t = canonicalize_x_10hz(x_r[tap])
                x10_clean = np.nan_to_num(x10_t, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                ra10 = x10_clean[:, self.i_ra]
                af4_10 = x10_clean[:, self.i_af4]
                sg2_10 = x10_clean[:, self.i_sgd2]
                sg4_10 = np.maximum(x10_clean[:, self.i_sgd4], x10_clean[:, self.i_sgg4])
                plb4_10 = x10_clean[:, self.i_plb4]

                l16_raw = predict_lgbm_10hz(self.lgb16['models'], x10_t, prior_shift=self.lgb16['prior_shift'])
                l4_raw = predict_lgbm_10hz(self.lgb4['models'], x10_t, prior_shift=self.lgb4['prior_shift'], col_idx=self.col_4s)
                c16 = self.cal16.push_10hz(l16_raw, ra10, af4_10)
                c4 = self.cal4.push_10hz(l4_raw, ra10, af4_10)

                p16 = (1.0 / (1.0 + np.exp(-np.clip(c16, -12.0, 12.0)))).astype(np.float32)
                p4 = (1.0 / (1.0 + np.exp(-np.clip(c4, -12.0, 12.0)))).astype(np.float32)
                aug10 = np.column_stack([x10_clean, c16, p16, c4, p4]).astype(np.float32)
                n10 = apply_standardizer(aug10, self.std_mean, self.std_std)

                g_idx_10 = np.arange(self.global_10_seen, self.global_10_seen + len(c16), dtype=np.int64)
                tap5 = (g_idx_10 % 2) == 0
                self.global_10_seen += len(c16)

                if np.any(tap5):
                    n5_new = n10[tap5]
                    ra5_new = ra10[tap5]
                    if self.norm5_b is None:
                        self.norm5_b = n5_new
                    else:
                        self.norm5_b = np.concatenate([self.norm5_b, n5_new], axis=0)
                    self.ra5_b = np.concatenate([self.ra5_b, ra5_new], axis=0)

                self.c16_b = np.concatenate([self.c16_b, c16])
                self.c4_b = np.concatenate([self.c4_b, c4])
                self.ra10_b = np.concatenate([self.ra10_b, ra10])
                self.af4_10_b = np.concatenate([self.af4_10_b, af4_10])
                self.sg2_10_b = np.concatenate([self.sg2_10_b, sg2_10])
                self.sg4_10_b = np.concatenate([self.sg4_10_b, sg4_10])
                self.plb4_10_b = np.concatenate([self.plb4_10_b, plb4_10])

        if self.norm5_b is None:
            return []

        n5_tot = self.base_5 + len(self.norm5_b)

        # 1. Advance BiLSTM-CRF fixed 200-step 5-Hz core blocks (+50 halo)
        new_bl5 = []
        while self.bl_next_core_5 < n5_tot:
            ce = min(n5_tot, self.bl_next_core_5 + BL_CORE_5HZ)
            if (not flush) and (ce + BL_HALO_5HZ > n5_tot):
                break
            ws = max(0, self.bl_next_core_5 - BL_HALO_5HZ)
            we = min(n5_tot, ce + BL_HALO_5HZ)
            win_arr = self.norm5_b[ws - self.base_5:we - self.base_5]
            rs = self.bl_next_core_5 - ws
            re = rs + (ce - self.bl_next_core_5)
            if self.bl_models and self.cfg.w_bilstm > 0.0:
                with torch.no_grad():
                    xt = torch.from_numpy(win_arr).unsqueeze(0).to(self.device)
                    mt_cpu = torch.ones((1, len(win_arr)), dtype=torch.bool)
                    lg_acc = np.zeros(ce - self.bl_next_core_5, dtype=np.float64)
                    for mdl in self.bl_models:
                        emit_cpu = mdl.encode(xt).detach().cpu()
                        log_m, _ = _crf_fb_batch(
                            emit_cpu, mt_cpu,
                            mdl.trans.detach().cpu(), mdl.start_s.detach().cpu(), mdl.end_s.detach().cpu()
                        )
                        lg_acc += (log_m[0, rs:re, 1] - log_m[0, rs:re, 0]).numpy()
                new_bl5.append(((lg_acc / float(len(self.bl_models))) + self.bl_prior_shift).astype(np.float32))
            else:
                new_bl5.append(np.zeros(ce - self.bl_next_core_5, dtype=np.float32))
            self.bl_next_core_5 = ce
        if new_bl5:
            self.bl5_b = np.concatenate([self.bl5_b] + new_bl5, axis=0)

        # 2. Advance ActionFormer fixed 1536-step 5-Hz windows (stride 1024)
        if self.cfg.use_af and self.af_models:
            starts = []
            if n5_tot <= AF_INFER_WIN_5HZ:
                if flush and self.af_next_win_idx == 0:
                    starts = [0]
                    self.af_next_win_idx = 1
            else:
                max_grid_s = n5_tot - AF_INFER_WIN_5HZ
                while self.af_next_win_idx * AF_INFER_STRIDE_5HZ <= max_grid_s:
                    starts.append(self.af_next_win_idx * AF_INFER_STRIDE_5HZ)
                    self.af_next_win_idx += 1
                if flush and ((n5_tot - AF_INFER_WIN_5HZ) % AF_INFER_STRIDE_5HZ != 0):
                    tail_s = n5_tot - AF_INFER_WIN_5HZ
                    if not starts or starts[-1] != tail_s:
                        starts.append(tail_s)

            act_wins = []
            for s in starts:
                e = min(n5_tot, s + AF_INFER_WIN_5HZ)
                ls, le = s - self.base_5, e - self.base_5
                if float(np.max(self.ra5_b[ls:le])) >= 0.20:
                    act_wins.append((s, self.norm5_b[ls:le]))
            if act_wins:
                for m_i, mdl in enumerate(self.af_models):
                    raw_5 = af_infer_windows(mdl, act_wins, self.device, min_score=0.015)
                    for (s5, e5), sc in raw_5:
                        sf = max(0.0, float(s5) * AF_RAW_STRIDE)
                        ef = float(e5) * AF_RAW_STRIDE
                        if ef - sf >= 60.0:
                            self.af_per_model_raw[m_i].append(((sf, ef), float(sc)))

        n_bl5_tot = self.bl5_base + len(self.bl5_b)
        if n_bl5_tot == 0:
            return []

        n10_ready = self.global_10_seen if flush else min(self.global_10_seen, max(0, (n_bl5_tot - 1) * 2 + 1))
        if n10_ready > self.calbl_done_global_10:
            idx_5 = (np.arange(len(self.bl5_b), dtype=np.float64) + float(self.bl5_base)) * 2.0
            idx_10_new = np.arange(self.calbl_done_global_10, n10_ready, dtype=np.float64)
            bl_10_new = np.interp(idx_10_new, idx_5, self.bl5_b.astype(np.float64)).astype(np.float32)
            loc_s = self.calbl_done_global_10 - self.base_10
            loc_e = n10_ready - self.base_10
            cbl_new = self.calbl.push_10hz(
                bl_10_new, self.ra10_b[loc_s:loc_e], self.af4_10_b[loc_s:loc_e]
            )
            self.cbl_b = np.concatenate([self.cbl_b, cbl_new], axis=0)
            self.calbl_done_global_10 = n10_ready

        # 3. Advance fixed 3000-step 10-Hz HMM blocks (+150 halo)
        n_cbl_tot = self.base_10 + len(self.cbl_b)
        hmm_advanced = False
        new_probs = []
        while self.hmm_next_core_10 < n_cbl_tot:
            ce = min(n_cbl_tot, self.hmm_next_core_10 + 3000)
            if (not flush) and (ce + 150 > n_cbl_tot):
                break
            ws = max(self.base_10, self.hmm_next_core_10 - 150)
            we = min(n_cbl_tot, ce + 150)
            l_ws = ws - self.base_10
            l_we = we - self.base_10
            blended_win = (
                self.cfg.w_lgb16 * self.c16_b[l_ws:l_we]
                + self.cfg.w_lgb4 * self.c4_b[l_ws:l_we]
                + self.cfg.w_bilstm * self.cbl_b[l_ws:l_we]
            ).astype(np.float32)
            p_win = hmm_smooth_10hz(
                blended_win,
                logit_bias=self.cfg.logit_bias,
                emit_scale=self.cfg.emit_scale,
                switch_cost=self.cfg.switch_cost,
                win_steps=4000,
                halo_steps=150,
            )
            rs = self.hmm_next_core_10 - ws
            re = rs + (ce - self.hmm_next_core_10)
            new_probs.append(p_win[rs:re])
            self.hmm_next_core_10 = ce
            hmm_advanced = True

        if new_probs:
            self.probs10_b = np.concatenate([self.probs10_b] + new_probs, axis=0)

        if (not hmm_advanced) and (not flush):
            return []
        if len(self.probs10_b) == 0 or len(self.f30_b) == 0:
            return []

        af_fused_props: list[tuple[tuple[float, float], float]] = []
        if self.cfg.use_af and self.af_models:
            max_f_30 = float(self.global_30_seen)
            per_m = [
                af_suppress_nms(
                    [((sf, min(ef, max_f_30)), sc) for (sf, ef), sc in m_raw if min(ef, max_f_30) - sf >= 60.0],
                    iou_threshold=0.35, max_segments=600,
                )
                for m_raw in self.af_per_model_raw
            ]
            af_fused_props = _wbf_1d_ensemble(per_m, iou_thr=0.45)

        n_prob_loc = len(self.probs10_b)
        n30_loc = len(self.f30_b) if flush else min(len(self.f30_b), n_prob_loc * 3)

        kin_sub = dict(
            frames_30=self.f30_b[:n30_loc],
            om_30=self.om30_b[:n30_loc],
            act_30=self.act30_b[:n30_loc],
            cx_30=self.cx30_b[:n30_loc],
            cy_30=self.cy30_b[:n30_loc],
            len_30=self.len30_b[:n30_loc],
            dir_act_thr=self.dir_act_thr,
            num_frames=self.global_30_seen,
            df_flow=None,
            sg2_10=self.sg2_10_b[:n_prob_loc],
            sg4_10=self.sg4_10_b[:n_prob_loc],
            plb4_10=self.plb4_10_b[:n_prob_loc],
        )
        loc_src = (
            (0.60 * self.c4_b[:n_prob_loc] + 0.40 * self.cbl_b[:n_prob_loc]).astype(np.float32)
            if self.cfg.w_bilstm > 0 else self.c4_b[:n_prob_loc]
        )

        cand_spans = [
            sp for sp in decode_spans_10hz(
                self.probs10_b, loc_src, af_fused_props, kin_sub, self.cfg,
                fps=self.fps, frame_offset_30=self.base_30
            )
            if int(sp['start_frame']) > self.last_emitted_end_frame
        ]

        if flush:
            if cand_spans:
                self.last_emitted_end_frame = max(int(sp['end_frame']) for sp in cand_spans)
            return cand_spans

        safe_lag_f = int(round((self.cfg.pause_gap_s + 4.0) * self.fps))
        horizon_frame = int(self.f30_b[n30_loc - 1]) - safe_lag_f
        if self.cfg.use_af and self.af_models:
            next_af_start_f = int(self.af_next_win_idx * AF_INFER_STRIDE_5HZ * AF_RAW_STRIDE) - int(round(4.0 * self.fps))
            horizon_frame = min(horizon_frame, next_af_start_f)
        if horizon_frame < 0:
            return []

        emitted = [sp for sp in cand_spans if int(sp['end_frame']) <= horizon_frame]
        open_spans = [sp for sp in cand_spans if int(sp['end_frame']) > horizon_frame]
        if emitted:
            self.last_emitted_end_frame = max(
                self.last_emitted_end_frame,
                max(int(sp['end_frame']) for sp in emitted),
            )

        if open_spans:
            safe_keep_f = int(open_spans[0]['start_frame']) - int(round(6.0 * self.fps))
        else:
            safe_keep_f = max(0, min(self.last_emitted_end_frame + 1, horizon_frame) - int(round(6.0 * self.fps)))
        safe_keep_30 = int(np.searchsorted(self.f30_b, safe_keep_f, side='left')) + self.base_30
        self._trim_buffers(safe_keep_30)
        return emitted
