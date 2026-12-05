"""Calibrated Multi-Scale LightGBM + 2-State Sticky HMM + Physics-Aware Span Decoder.

Provides:
  1. `OnlineActiveLogitCalibrator`: Causal fixed-tick (`300` frames = `10 s`) active-background
     logit normalizer resolving cross-tank camera zoom / wide-angle attenuation while preserving
     exact chunk-size invariance across `X = 2000, 3000, 10000` frames vs whole-video execution.
  2. Multi-scale `LightGBM` (`lgb_16s` full 0.5-16s + `lgb_4s` local <=4s short-bout head)
     with balanced inner-video OOF fitting (`fit_fold_10hz_lgbm_oof`, `predict_lgbm_10hz`).
  3. Batched TorchScript 2-state sticky HMM Forward-Backward smoother (`hmm_smooth_10hz`).
  4. Physics-aware hysteresis span decoder (`SpanDecoderConfig`, `decode_spans_10hz`) and
     leak-free OOF hyperparameter tuner (`tune_span_decoder_oof`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import math
import warnings
import numpy as np
import torch

import detect
from evaluation import metrics as repo_metrics
from multiscale_features import boundary_sample_weights

warnings.filterwarnings('ignore', message=".*'eval_set' is deprecated.*")


# -----------------------------------------------------------------------------
# 1. Causal Fixed-Tick Per-Tank Active-Frame Logit Calibrator
# -----------------------------------------------------------------------------

@dataclass
class LogitCalibratorConfig:
    ref_q: float = -5.85
    q_pct: float = 65.0           # <= 70th pct of active frames is immune to circling prevalence
    gain: float = 2.0             # Compensates tree negative-floor compression on wide tanks
    min_shift: float = -0.35      # Protects high-activity spawning tanks (e.g. 0007_vid_day05)
    max_shift: float = 2.75       # Lifts attenuated wide-angle tanks (e.g. 0031_vid)
    tick_10hz: int = 100          # Fixed 100 steps @ 10 Hz = 300 raw frames = 10.0 s
    sample_stride: int = 3
    max_buffer_samples: int = 50000
    prior_n0: float = 250.0       # Cold-start Bayesian shrinkage for early streaming chunks
    min_rel_act: float = 0.25
    clip_abs: float = 8.5


class OnlineActiveLogitCalibrator:
    """Chunk-size-invariant causal active-background logit normalizer."""

    def __init__(self, cfg: LogitCalibratorConfig):
        self.cfg = cfg
        self.buf: deque[float] = deque(maxlen=int(cfg.max_buffer_samples))
        self.steps_seen: int = 0
        self.active_seen: int = 0
        self.cur_q: float = float(cfg.ref_q)

    def _recompute_q(self) -> None:
        n_obs = float(len(self.buf) * self.cfg.sample_stride)
        if len(self.buf) < 15:
            return
        w = n_obs / (float(self.cfg.prior_n0) + n_obs)
        arr = np.fromiter(self.buf, dtype=np.float64)
        obs_q = float(np.percentile(arr, float(self.cfg.q_pct)))
        self.cur_q = (1.0 - w) * float(self.cfg.ref_q) + w * obs_q

    def current_shift(self) -> float:
        raw_s = float(self.cfg.gain) * (float(self.cfg.ref_q) - self.cur_q)
        return float(np.clip(raw_s, float(self.cfg.min_shift), float(self.cfg.max_shift)))

    def push_10hz(self,
                  logits_10: np.ndarray,
                  rel_act_10: np.ndarray,
                  actf4_10: np.ndarray) -> np.ndarray:
        """Normalize arbitrary-length 10-Hz chunk identically across any chunk size `X`."""
        n = len(logits_10)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        out = np.empty(n, dtype=np.float32)
        tick = int(self.cfg.tick_10hz)
        s_stride = int(self.cfg.sample_stride)
        min_ra = float(self.cfg.min_rel_act)
        c_lim = float(self.cfg.clip_abs)

        idx = 0
        while idx < n:
            rem = tick - (self.steps_seen % tick)
            step = min(rem, n - idx)
            end_i = idx + step

            sub_l = logits_10[idx:end_i].astype(np.float64)
            sub_ra = rel_act_10[idx:end_i].astype(np.float64)
            sub_af4 = actf4_10[idx:end_i].astype(np.float64)

            pos_rel = np.flatnonzero(sub_ra >= min_ra)
            n_pos = len(pos_rel)
            if n_pos > 0:
                first_m = (-self.active_seen) % s_stride
                sel_rel = pos_rel[first_m::s_stride]
                if len(sel_rel) > 0:
                    self.buf.extend(sub_l[sel_rel].tolist())
                self.active_seen += n_pos

            if self.steps_seen == 0 and len(self.buf) >= 15:
                self._recompute_q()

            shift = self.current_shift()
            gate = np.clip(np.maximum(sub_ra, sub_af4) / 0.18, 0.0, 1.0)
            eff_shift = shift * gate if shift > 0.0 else shift
            out[idx:end_i] = np.clip(sub_l + eff_shift, -c_lim, c_lim).astype(np.float32)

            self.steps_seen += step
            if (self.steps_seen % tick) == 0:
                self._recompute_q()
            idx = end_i

        return out


def compute_fold_ref_q(train_logits_10hz: dict[str, np.ndarray],
                       train_rel_act_10hz: dict[str, np.ndarray],
                       q_pct: float = 65.0,
                       min_rel_act: float = 0.25) -> float:
    """Compute leak-free reference active background quantile across training tanks."""
    qs = []
    for vid, lg in train_logits_10hz.items():
        ra = train_rel_act_10hz[vid]
        m = ra >= min_rel_act
        if np.any(m):
            qs.append(float(np.percentile(lg[m], q_pct)))
    return float(np.median(qs)) if qs else -5.85


def calibrate_stream_map(raw_map: dict[str, np.ndarray],
                         records: dict[str, dict],
                         ref_q: float,
                         gain: float) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Apply causal fixed-tick `OnlineActiveLogitCalibrator` to each video's 10-Hz logits."""
    out_map: dict[str, np.ndarray] = {}
    end_shifts: dict[str, float] = {}
    for vid, lg in raw_map.items():
        kin = records[vid]['kin']
        cal_obj = OnlineActiveLogitCalibrator(LogitCalibratorConfig(ref_q=ref_q, gain=gain))
        out_map[vid] = cal_obj.push_10hz(lg, kin['ra_10'], kin['af4_10'])
        end_shifts[vid] = round(cal_obj.current_shift(), 3)
    return out_map, end_shifts


# -----------------------------------------------------------------------------
# 2. Multi-Scale / Local-4s LightGBM OOF Fitting & 10-Hz Prediction
# -----------------------------------------------------------------------------

LGBM_DEFAULT_PARAMS = dict(
    objective='binary',
    n_estimators=380,
    learning_rate=0.04,
    num_leaves=31,
    max_depth=6,
    min_child_samples=80,
    subsample=0.80,
    subsample_freq=1,
    colsample_bytree=0.72,
    reg_alpha=1.5,
    reg_lambda=6.0,
    max_bin=127,
    n_jobs=2,
    verbose=-1,
)


def predict_lgbm_10hz(models: list,
                      x_10: np.ndarray,
                      prior_shift: float = 0.0,
                      col_idx: np.ndarray | None = None) -> np.ndarray:
    """Predict calibrated log-odds directly via C++ `booster_.predict(raw_score=True)`."""
    if len(x_10) == 0:
        return np.zeros(0, dtype=np.float32)
    x_in = x_10[:, col_idx] if col_idx is not None else x_10
    acc = np.zeros(len(x_in), dtype=np.float64)
    for mdl in models:
        bst = getattr(mdl, 'booster_', mdl)
        acc += bst.predict(x_in, raw_score=True)
    return ((acc / float(len(models))) + float(prior_shift)).astype(np.float32)


def fit_regularized_lgbm(x_train: np.ndarray,
                         y_train: np.ndarray,
                         w_train: np.ndarray,
                         n_estimators: int = 380,
                         seed: int = 42):
    """Fit deterministic regularized LightGBM classifier."""
    import lightgbm as lgb

    params = dict(LGBM_DEFAULT_PARAMS, n_estimators=int(n_estimators), random_state=int(seed))
    clf = lgb.LGBMClassifier(**params)
    clf.fit(x_train, y_train, sample_weight=w_train)
    return clf


def fit_fold_10hz_lgbm_oof(train_recs: list[dict],
                           feat_names: list[str],
                           col_idx: np.ndarray | None = None,
                           boundary_mode: str = 'soft_ramp',
                           k_frames: int = 15,
                           require_active_pos: bool = False,
                           n_estimators: int = 380,
                           seed: int = 42) -> dict:
    """Fit 3-fold balanced video-grouped OOF + 1 full-training-set LightGBM."""
    i_af4 = feat_names.index('actf_4p0s')

    tot_steps = sum(len(r['x_10hz_tree']) for r in train_recs)
    tot_pos = sum(int(r['lgb_samp']['y_hard'].sum()) for r in train_recs)
    pi_real = np.clip(tot_pos / max(1.0, float(tot_steps)), 1e-4, 0.5)

    def _pack(recs: list[dict]):
        xs, ys, ws = [], [], []
        for r in recs:
            idx = r['lgb_samp']['indices']
            yh = r['lgb_samp']['y_hard'][idx]
            db = r['lgb_samp']['dist_boundary'][idx]
            if require_active_pos:
                af4 = np.nan_to_num(r['x_10hz_tree'][idx, i_af4], nan=0.0)
                keep_m = (yh == 0) | (af4 >= 0.18)
                idx = idx[keep_m]
                yh = yh[keep_m]
                db = db[keep_m]
            xm = r['x_10hz_tree'][idx]
            if col_idx is not None:
                xm = xm[:, col_idx]
            w = boundary_sample_weights(db, mode=boundary_mode, k_frames=k_frames)
            ok = w > 0.0
            xs.append(xm[ok])
            ys.append(yh[ok])
            ws.append(w[ok])
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(ws, axis=0)

    x_all, y_all, w_all = _pack(train_recs)
    pi_train = np.clip(float(y_all.mean()), 1e-4, 0.9)
    prior_shift = float(np.log(pi_real / (1.0 - pi_real)) - np.log(pi_train / (1.0 - pi_train)))

    ordered = sorted(train_recs, key=lambda r: int(r['lgb_samp']['y_hard'].sum()))
    n_splits = min(3, len(ordered))
    groups = [ordered[g::n_splits] for g in range(n_splits)]

    inner_models = []
    oof_10hz: dict[str, np.ndarray] = {}
    for g_i in range(n_splits):
        val_r = groups[g_i]
        fit_r = [r for k in range(n_splits) if k != g_i for r in groups[k]]
        xf, yf, wf = _pack(fit_r)
        mdl = fit_regularized_lgbm(xf, yf, wf, n_estimators=n_estimators, seed=seed + g_i * 13)
        inner_models.append(mdl)
        for vr in val_r:
            oof_10hz[vr['video_id']] = predict_lgbm_10hz(
                [mdl], vr['x_10hz_tree'], prior_shift=prior_shift, col_idx=col_idx
            )

    full_trees = int(round(n_estimators * 1.10))
    full_mdl = fit_regularized_lgbm(x_all, y_all, w_all, n_estimators=full_trees, seed=seed + 97)
    return dict(
        models=inner_models + [full_mdl],
        prior_shift=prior_shift,
        oof_10hz=oof_10hz,
        full_trees=full_trees,
    )


# -----------------------------------------------------------------------------
# 3. Fast Batched 10-Hz 2-State Sticky HMM Forward-Backward Smoother
# -----------------------------------------------------------------------------

@torch.jit.script
def _hmm_fb_batched_jit(logit_1: torch.Tensor, switch_cost: float) -> torch.Tensor:
    """Batched 2-state Forward-Backward posteriors `P(y=1 | X)` for `(B, L)` tensor."""
    bsz, seq_len = logit_1.shape
    t_mat = torch.tensor([[0.0, -switch_cost],
                          [-switch_cost, 0.0]], dtype=torch.float32, device=logit_1.device).unsqueeze(0)
    z_col = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=logit_1.device)
    emit = torch.cat([z_col, logit_1.unsqueeze(2)], dim=2)

    alphas = torch.empty((bsz, seq_len, 2), dtype=torch.float32, device=logit_1.device)
    a_cur = emit[:, 0, :]
    alphas[:, 0, :] = a_cur
    for t in range(1, seq_len):
        scores = a_cur.unsqueeze(2) + t_mat + emit[:, t, :].unsqueeze(1)
        a_cur = torch.logsumexp(scores, dim=1)
        a_cur = a_cur - torch.amax(a_cur, dim=1, keepdim=True)
        alphas[:, t, :] = a_cur

    b_cur = torch.zeros((bsz, 2), dtype=torch.float32, device=logit_1.device)
    post_1 = torch.empty((bsz, seq_len), dtype=torch.float32, device=logit_1.device)
    log_m_last = alphas[:, seq_len - 1, :] + b_cur
    post_1[:, seq_len - 1] = torch.sigmoid(log_m_last[:, 1] - log_m_last[:, 0])

    for idx in range(seq_len - 1):
        t = seq_len - 2 - idx
        msg = t_mat + (emit[:, t + 1, :] + b_cur).unsqueeze(1)
        b_cur = torch.logsumexp(msg, dim=2)
        b_cur = b_cur - torch.amax(b_cur, dim=1, keepdim=True)
        log_m = alphas[:, t, :] + b_cur
        post_1[:, t] = torch.sigmoid(log_m[:, 1] - log_m[:, 0])
    return post_1


def hmm_smooth_10hz(logits_10: np.ndarray,
                    logit_bias: float = -0.8,
                    emit_scale: float = 0.35,
                    switch_cost: float = 5.5,
                    win_steps: int = 3000,
                    halo_steps: int = 150) -> np.ndarray:
    """Smooth 10-Hz log-odds on fixed 3000-step blocks (`~1 ms` on GPU/CPU)."""
    n = len(logits_10)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    scaled = (float(emit_scale) * (logits_10.astype(np.float32) - float(logit_bias))).astype(np.float32)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if n <= win_steps + 2 * halo_steps:
        with torch.no_grad():
            t_in = torch.from_numpy(scaled).unsqueeze(0).to(dev)
            return _hmm_fb_batched_jit(t_in, float(switch_cost))[0].cpu().numpy()

    windows = []
    meta = []
    pos = 0
    while pos < n:
        ep = min(n, pos + win_steps)
        ws = max(0, pos - halo_steps)
        we = min(n, ep + halo_steps)
        windows.append(scaled[ws:we])
        meta.append((pos, ep, pos - ws, (pos - ws) + (ep - pos)))
        pos = ep

    max_w = max(len(w) for w in windows)
    pad = np.zeros((len(windows), max_w), dtype=np.float32)
    for i, w in enumerate(windows):
        pad[i, :len(w)] = w
        if len(w) < max_w:
            pad[i, len(w):] = w[-1]
    with torch.no_grad():
        p_pad = _hmm_fb_batched_jit(torch.from_numpy(pad).to(dev), float(switch_cost)).cpu().numpy()
    out = np.empty(n, dtype=np.float32)
    for i, (cs, ce, rs, re) in enumerate(meta):
        out[cs:ce] = p_pad[i, rs:re]
    return out


# -----------------------------------------------------------------------------
# 4. Physics- & Boundary-Aware Span Decoder + Fast OOF Tuner
# -----------------------------------------------------------------------------

@dataclass
class SpanDecoderConfig:
    cal_gain: float = 2.0
    w_lgb16: float = 0.45
    w_lgb4: float = 0.20
    w_bilstm: float = 0.35
    logit_bias: float = -1.0
    emit_scale: float = 0.35
    switch_cost: float = 5.5
    thr_open: float = 0.62
    thr_close: float = 0.25
    base_gap_s: float = 1.4
    pause_gap_s: float = 3.6
    max_pause_drift_l: float = 2.5
    min_dur_s: float = 2.4
    short_dur_ceil_s: float = 5.2
    short_prob_boost: float = 0.08
    short_min_sg4: float = 0.48
    use_af: bool = True
    af_split_min_sc: float = 0.12
    af_split_sg2_max: float = 0.22
    af_split_plb4_max: float = 0.32
    af_rescue_sc: float = 0.22
    af_rescue_loc_p: float = 0.58
    af_score_wt: float = 0.35

    def to_dict(self) -> dict:
        return asdict(self)


def _fast_dir_slice(om_arr: np.ndarray, act_arr: np.ndarray,
                    s: int, e: int, act_thr: float, min_valid: int = 5) -> str | None:
    sub_act = act_arr[s:e]
    valid = sub_act >= act_thr
    if int(valid.sum()) < min_valid:
        return None
    sub_om = om_arr[s:e][valid]
    pos = int((sub_om > 0).sum())
    neg = int((sub_om < 0).sum())
    if pos != neg:
        return 'CW' if pos > neg else 'CCW'
    m = float(sub_om.mean())
    if m == 0.0:
        return None
    return 'CW' if m > 0 else 'CCW'


def _mean_centroid_slice(cx_arr: np.ndarray, cy_arr: np.ndarray,
                         act_arr: np.ndarray, s: int, e: int, act_thr: float
                         ) -> tuple[float, float] | None:
    valid = (act_arr[s:e] >= act_thr) & np.isfinite(cx_arr[s:e]) & np.isfinite(cy_arr[s:e])
    if int(valid.sum()) < 3:
        return None
    return float(cx_arr[s:e][valid].mean()), float(cy_arr[s:e][valid].mean())


def _split_direction_reversals(runs: list[tuple[int, int]],
                               om_arr: np.ndarray,
                               act_arr: np.ndarray,
                               act_thr: float,
                               min_dur: int,
                               fps: float) -> list[tuple[int, int]]:
    win = max(15, int(round(1.5 * fps)))
    kern = np.ones(win, dtype=np.float64) / float(win)
    out: list[tuple[int, int]] = []
    for s, e in runs:
        if (e - s) < 2 * min_dur:
            out.append((s, e))
            continue
        sg = np.where(act_arr[s:e] >= act_thr, np.sign(om_arr[s:e]), 0.0)
        sm = np.convolve(sg, kern, mode='same')
        if not (int((sm > 0.35).sum()) >= min_dur and int((sm < -0.35).sum()) >= min_dur):
            out.append((s, e))
            continue
        best_cut = -1
        best_contrast = 0.0
        step_chk = max(1, min_dur // 4)
        for rel in range(min_dur, (e - s) - min_dur + 1, step_chk):
            m_l = float(sm[:rel].mean())
            m_r = float(sm[rel:].mean())
            if m_l * m_r < -0.09:
                c = abs(m_l - m_r)
                if c > best_contrast:
                    best_contrast = c
                    best_cut = s + rel
        if best_cut > s:
            out.append((s, best_cut))
            out.append((best_cut, e))
        else:
            out.append((s, e))
    return out


def prepare_video_kinematics(rec: dict, feat_names: list[str]) -> dict[str, np.ndarray | float | int]:
    """Pre-extract fast numpy arrays once per video for `<2s` OOF decoder tuning."""
    df = rec['df_cal']
    x10 = np.nan_to_num(rec['x_10hz_tree'], nan=0.0)
    i_ra = feat_names.index('rel_act')
    i_af4 = feat_names.index('actf_4p0s')
    i_sgd2 = feat_names.index('sg_dom_2p0s')
    i_sgd4 = feat_names.index('sg_dom_4p0s')
    i_sgg4 = feat_names.index('sg_glob_4p0s')
    i_plb4 = feat_names.index('pause_locked_bridge_4s')
    return dict(
        frames_30=df['frame'].values.astype(np.int64),
        om_30=df['rot_omega'].values.astype(np.float64),
        act_30=df['activity'].values.astype(np.float64),
        cx_30=df['cx'].values.astype(np.float64),
        cy_30=df['cy'].values.astype(np.float64),
        len_30=np.sqrt(np.maximum(df['online_act_scale'].values.astype(np.float64), 12.0)),
        dir_act_thr=float(rec['dir_act_thr']),
        num_frames=int(rec['num_frames']),
        df_flow=df,
        ra_10=x10[:, i_ra].astype(np.float32),
        af4_10=x10[:, i_af4].astype(np.float32),
        sg2_10=x10[:, i_sgd2].astype(np.float32),
        sg4_10=np.maximum(x10[:, i_sgd4], x10[:, i_sgg4]).astype(np.float32),
        plb4_10=x10[:, i_plb4].astype(np.float32),
    )


def decode_spans_10hz(probs_10: np.ndarray,
                      loc4_logits_10: np.ndarray,
                      af_props: list[tuple[tuple[float, float], float]],
                      kin: dict,
                      cfg: SpanDecoderConfig,
                      fps: float = 30.0,
                      frame_offset_30: int = 0) -> list[dict]:
    """Decode spans from 10-Hz posteriors (+ optional ActionFormer proposals) in <1 ms."""
    n10 = len(probs_10)
    if n10 == 0:
        return []

    n30 = len(kin['frames_30'])
    frames_30 = kin['frames_30']
    om_30 = kin['om_30']
    act_30 = kin['act_30']
    cx_30 = kin['cx_30']
    cy_30 = kin['cy_30']
    len_30 = kin['len_30']
    dir_thr = float(kin['dir_act_thr'])
    sg2_10 = kin['sg2_10']
    sg4_10 = kin['sg4_10']
    plb4_10 = kin['plb4_10']

    loc_p_10 = 1.0 / (1.0 + np.exp(-np.clip(0.45 * (loc4_logits_10 - cfg.logit_bias), -15.0, 15.0)))

    thr_hi = float(cfg.thr_open)
    thr_lo = min(thr_hi, float(cfg.thr_close))
    m_lo = probs_10 >= thr_lo

    runs_30: list[tuple[int, int]] = []
    if np.any(m_lo):
        pad = np.empty(n10 + 2, dtype=np.int8)
        pad[0] = 0
        pad[1:-1] = m_lo.view(np.int8)
        pad[-1] = 0
        df = np.diff(pad)
        ss = np.flatnonzero(df == 1)
        ee = np.flatnonzero(df == -1)
        for s10, e10 in zip(ss, ee):
            if float(probs_10[s10:e10].max()) >= thr_hi:
                s30 = min(n30 - 1, int(s10) * 3)
                e30 = min(n30, int(e10) * 3)
                if e30 > s30:
                    runs_30.append((s30, e30))

    base_gap = max(0, int(round(cfg.base_gap_s * fps)))
    pause_gap = max(base_gap, int(round(cfg.pause_gap_s * fps)))
    min_dur = max(1, int(round(cfg.min_dur_s * fps)))

    merged: list[list[int]] = []
    for s, e in runs_30:
        if not merged:
            merged.append([s, e])
            continue
        ps, pe = merged[-1]
        gap = s - pe
        if gap <= pause_gap:
            d1 = _fast_dir_slice(om_30, act_30, ps, pe, dir_thr)
            d2 = _fast_dir_slice(om_30, act_30, s, e, dir_thr)
            same_d = (d1 is None or d2 is None or d1 == d2)
            can_m = False
            if gap <= base_gap and same_d:
                can_m = True
            elif gap <= pause_gap and (d1 is not None and d2 is not None and d1 == d2):
                c1 = _mean_centroid_slice(cx_30, cy_30, act_30, max(ps, pe - 90), pe, dir_thr * 0.5)
                c2 = _mean_centroid_slice(cx_30, cy_30, act_30, s, min(e, s + 90), dir_thr * 0.5)
                if c1 is not None and c2 is not None:
                    loc_l = float(len_30[min(pe, n30 - 1)])
                    dist_l = math.hypot(c2[0] - c1[0], c2[1] - c1[1]) / max(loc_l, 4.0)
                    d_gap = _fast_dir_slice(om_30, act_30, pe, s, dir_thr, min_valid=15)
                    if dist_l <= cfg.max_pause_drift_l and not (d_gap is not None and d_gap != d1):
                        can_m = True
            if can_m:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        else:
            merged.append([s, e])

    cand_runs = _split_direction_reversals(
        [(a, b) for a, b in merged], om_30, act_30, dir_thr, min_dur=min_dur, fps=fps
    )

    local_af: list[tuple[int, int, float]] = []
    if cfg.use_af and af_props:
        for (gsf, gef), sc in af_props:
            ls = int(round(gsf)) - frame_offset_30
            le = int(round(gef)) - frame_offset_30
            if le <= 0 or ls >= n30:
                continue
            ls = max(0, ls)
            le = min(n30, le)
            if le - ls >= min_dur:
                local_af.append((ls, le, float(sc)))
        local_af.sort(key=lambda r: (r[0], -r[2]))

    if cfg.use_af and local_af and cand_runs:
        split_runs: list[tuple[int, int]] = []
        for s, e in cand_runs:
            if (e - s) < max(2 * min_dur, int(round(8.0 * fps))):
                split_runs.append((s, e))
                continue
            inside = []
            for as_, ae_, asc in local_af:
                if asc < cfg.af_split_min_sc:
                    continue
                inter = min(e, ae_) - max(s, as_)
                if inter >= 0.60 * (ae_ - as_):
                    if not inside or as_ >= inside[-1][1] - int(round(1.0 * fps)):
                        inside.append((as_, ae_, asc))
                    elif asc > inside[-1][2]:
                        inside[-1] = (as_, ae_, asc)
            if len(inside) < 2:
                split_runs.append((s, e))
                continue

            cuts = [s]
            for k in range(len(inside) - 1):
                b_prev = inside[k][1]
                a_next = inside[k + 1][0]
                z_lo_10 = max((cuts[-1] + min_dur) // 3, (b_prev - 30) // 3)
                z_hi_10 = min((e - min_dur) // 3, (a_next + 30) // 3 + 1)
                if z_hi_10 > z_lo_10:
                    val_score = 0.5 * loc_p_10[z_lo_10:z_hi_10] + 0.5 * sg2_10[z_lo_10:z_hi_10]
                    m_rel = int(np.argmin(val_score))
                    m_10 = z_lo_10 + m_rel
                    if (float(sg2_10[m_10]) <= cfg.af_split_sg2_max
                            and float(plb4_10[m_10]) <= cfg.af_split_plb4_max):
                        cuts.append(m_10 * 3)
            cuts.append(e)
            for c_i in range(len(cuts) - 1):
                if cuts[c_i + 1] - cuts[c_i] >= min_dur:
                    split_runs.append((cuts[c_i], cuts[c_i + 1]))
        cand_runs = split_runs

    short_ceil_f = int(round(cfg.short_dur_ceil_s * fps))
    thr_short_p85 = min(0.96, thr_hi + float(cfg.short_prob_boost))

    kept_runs: list[tuple[int, int, float]] = []
    for s, e in cand_runs:
        dur_f = e - s
        if dur_f < min_dur:
            continue
        s10, e10 = max(0, s // 3), min(n10, max(s // 3 + 1, (e + 2) // 3))
        seg_p = probs_10[s10:e10]
        p_mean = float(seg_p.mean())
        p_85 = float(np.percentile(seg_p, 85))
        if dur_f < short_ceil_f:
            sg4_mx = float(sg4_10[s10:e10].max())
            loc_85 = float(np.percentile(loc_p_10[s10:e10], 85))
            if max(p_85, loc_85) < thr_short_p85 or sg4_mx < cfg.short_min_sg4:
                continue
        raw_conf = 0.55 * p_mean + 0.45 * p_85
        kept_runs.append((s, e, raw_conf))

    if cfg.use_af and local_af and cfg.af_rescue_sc < 0.99:
        for as_, ae_, asc in local_af:
            dur_f = ae_ - as_
            if dur_f < min_dur or dur_f > int(round(14.0 * fps)) or asc < cfg.af_rescue_sc:
                continue
            ov_u = max(
                (max(0, min(ae_, ke) - max(as_, ks))
                 / float(max(1, (ae_ - as_) + (ke - ks) - max(0, min(ae_, ke) - max(as_, ks))))
                 for ks, ke, _ in kept_runs),
                default=0.0,
            )
            if ov_u >= 0.20:
                continue
            s10, e10 = max(0, as_ // 3), min(n10, max(as_ // 3 + 1, (ae_ + 2) // 3))
            loc_85 = float(np.percentile(loc_p_10[s10:e10], 85))
            ens_85 = float(np.percentile(probs_10[s10:e10], 85))
            sg4_mx = float(sg4_10[s10:e10].max())
            if max(loc_85, ens_85) >= cfg.af_rescue_loc_p and sg4_mx >= max(0.50, cfg.short_min_sg4):
                kept_runs.append((as_, ae_, 0.55 * max(loc_85, ens_85) + 0.45 * asc))
        kept_runs.sort(key=lambda r: (r[0], r[1]))

    spans: list[dict] = []
    for s, e, raw_conf in kept_runs:
        dur_s = (e - s) / fps
        af_boost = 0.0
        if cfg.use_af and local_af:
            best_af = 0.0
            for as_, ae_, asc in local_af:
                inter = max(0, min(e, ae_) - max(s, as_))
                if inter > 0:
                    u = inter / float((e - s) + (ae_ - as_) - inter)
                    if u >= 0.35 and asc > best_af:
                        best_af = asc
            af_boost = cfg.af_score_wt * best_af

        score = float(raw_conf * (1.0 + af_boost) * math.tanh(max(dur_s, 1.0) / 6.0))
        start_f = int(frames_30[s])
        end_f = int(frames_30[min(e - 1, n30 - 1)])
        d = _fast_dir_slice(om_30, act_30, s, e, dir_thr, min_valid=6)
        if d is None:
            if kin.get('df_flow') is not None:
                d = detect.direction_on_span(kin['df_flow'], start_f, end_f, activity_thr=int(dir_thr), min_valid_frames=5)
            else:
                d = _fast_dir_slice(om_30, act_30, s, e, dir_thr, min_valid=1)
        spans.append(dict(
            start_frame=start_f,
            end_frame=end_f,
            direction=d if d is not None else 'CW',
            score=score,
        ))
    return spans


def _fast_interval_metrics(preds: list[dict], gt_merged: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Exact `(F1@50, mAP@{10,30,50,70}, Frame_F1)` in <0.1 ms without 1M-frame arrays."""
    if not gt_merged:
        return 0.0, 0.0, 0.0
    pred_inc = repo_metrics.merge([(int(p['start_frame']), int(p['end_frame'])) for p in preds])

    used_g = set()
    tp50 = 0
    for ps, pe in pred_inc:
        best_u, best_j = 0.0, -1
        for j, (gs, ge) in enumerate(gt_merged):
            if j in used_g:
                continue
            inter = max(0, min(pe, ge) - max(ps, gs) + 1)
            if inter == 0:
                continue
            u = inter / float((pe - ps + 1) + (ge - gs + 1) - inter)
            if u > best_u:
                best_u, best_j = u, j
        if best_u >= 0.50 and best_j >= 0:
            tp50 += 1
            used_g.add(best_j)
    n_p, n_g = len(pred_inc), len(gt_merged)
    f1_50 = (2.0 * tp50 / (n_p + n_g)) if (n_p + n_g) > 0 else 0.0

    gt_f = sum(ge - gs + 1 for gs, ge in gt_merged)
    pr_f = sum(pe - ps + 1 for ps, pe in pred_inc)
    tp_f = 0
    gi = 0
    for ps, pe in pred_inc:
        while gi < n_g and gt_merged[gi][1] < ps:
            gi += 1
        k = gi
        while k < n_g and gt_merged[k][0] <= pe:
            tp_f += max(0, min(pe, gt_merged[k][1]) - max(ps, gt_merged[k][0]) + 1)
            k += 1
    frm_f1 = (2.0 * tp_f / (gt_f + pr_f)) if (gt_f + pr_f) > 0 else 0.0

    gt_ho = [(float(gs), float(ge + 1)) for gs, ge in gt_merged]
    pred_sc = [(float(p['start_frame']), float(p['end_frame'] + 1), float(p['score'])) for p in preds]
    ap_d = repo_metrics.map_at_tiou(gt_ho, pred_sc, taus=(10, 30, 50, 70))
    return float(f1_50), float(ap_d['map_avg']), float(frm_f1)


def tune_span_decoder_oof(train_vids: list[str],
                          kins: dict[str, dict],
                          gts_merged: dict[str, list[tuple[int, int]]],
                          cal_lgb16: dict[str, np.ndarray],
                          cal_lgb4: dict[str, np.ndarray],
                          cal_bilstm: dict[str, np.ndarray],
                          af_oof_props: dict[str, list],
                          weight_candidates: list[tuple[float, float, float]],
                          use_af: bool = False) -> tuple[SpanDecoderConfig, float]:
    """Leak-free OOF search optimizing mean + bottom-2 worst-video F1@50 + mAP + FrameF1."""
    best_cfg = SpanDecoderConfig(use_af=use_af)
    best_obj = -1e9

    for w16, w4, wbl in weight_candidates:
        blended = {
            v: (w16 * cal_lgb16[v] + w4 * cal_lgb4[v] + wbl * cal_bilstm[v]).astype(np.float32)
            for v in train_vids
        }
        loc_src = {
            v: (0.60 * cal_lgb4[v] + 0.40 * cal_bilstm[v]).astype(np.float32) if wbl > 0 else cal_lgb4[v]
            for v in train_vids
        }
        for l_bias in (-1.3, -0.8, -0.3):
            probs_map = {
                v: hmm_smooth_10hz(blended[v], logit_bias=l_bias, emit_scale=0.35, switch_cost=5.5)
                for v in train_vids
            }
            for thr_open in (0.48, 0.60, 0.72):
                for thr_close in (0.22, 0.32):
                    for p_gap in (2.4, 4.0):
                        cand = SpanDecoderConfig(
                            w_lgb16=w16, w_lgb4=w4, w_bilstm=wbl,
                            logit_bias=l_bias, thr_open=thr_open, thr_close=thr_close,
                            pause_gap_s=p_gap, use_af=use_af,
                            af_rescue_sc=(0.24 if use_af else 1.0),
                        )
                        f50s, maps, frms = [], [], []
                        degenerate = False
                        for v in train_vids:
                            sps = decode_spans_10hz(
                                probs_map[v], loc_src[v], af_oof_props[v] if use_af else [],
                                kins[v], cand
                            )
                            if len(sps) > 450:
                                degenerate = True
                                break
                            f50, mp, ff = _fast_interval_metrics(sps, gts_merged[v])
                            f50s.append(f50)
                            maps.append(mp)
                            frms.append(ff)
                        if degenerate:
                            continue
                        f50_sorted = sorted(f50s)
                        obj = (0.48 * float(np.mean(f50s))
                               + 0.24 * float(np.mean(f50_sorted[:2]))
                               + 0.18 * float(np.mean(maps))
                               + 0.10 * float(np.mean(frms)))
                        if obj > best_obj:
                            best_obj = obj
                            best_cfg = cand

    if use_af:
        blended = {
            v: (best_cfg.w_lgb16 * cal_lgb16[v] + best_cfg.w_lgb4 * cal_lgb4[v] + best_cfg.w_bilstm * cal_bilstm[v]).astype(np.float32)
            for v in train_vids
        }
        loc_src = {
            v: (0.60 * cal_lgb4[v] + 0.40 * cal_bilstm[v]).astype(np.float32) if best_cfg.w_bilstm > 0 else cal_lgb4[v]
            for v in train_vids
        }
        probs_map = {
            v: hmm_smooth_10hz(blended[v], logit_bias=best_cfg.logit_bias, emit_scale=0.35, switch_cost=5.5)
            for v in train_vids
        }
        for split_sc, split_sg2 in ((0.10, 0.24), (0.16, 0.18), (0.99, 0.0)):
            for resc_sc, resc_lp in ((0.18, 0.54), (0.25, 0.62), (0.99, 0.99)):
                cand = SpanDecoderConfig(
                    **{**best_cfg.to_dict(),
                       'af_split_min_sc': split_sc,
                       'af_split_sg2_max': split_sg2,
                       'af_rescue_sc': resc_sc,
                       'af_rescue_loc_p': resc_lp}
                )
                f50s, maps, frms = [], [], []
                degenerate = False
                for v in train_vids:
                    sps = decode_spans_10hz(
                        probs_map[v], loc_src[v], af_oof_props[v], kins[v], cand
                    )
                    if len(sps) > 450:
                        degenerate = True
                        break
                    f50, mp, ff = _fast_interval_metrics(sps, gts_merged[v])
                    f50s.append(f50)
                    maps.append(mp)
                    frms.append(ff)
                if degenerate:
                    continue
                f50_sorted = sorted(f50s)
                obj = (0.48 * float(np.mean(f50s))
                       + 0.24 * float(np.mean(f50_sorted[:2]))
                       + 0.18 * float(np.mean(maps))
                       + 0.10 * float(np.mean(frms)))
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = cand

    return best_cfg, float(best_obj)
