"""Multi-scale optical-flow & MOG2 features, causal tank calibration, and 10-Hz sampling.

Operates on cached 30-fps Optical-Flow + MOG2 parquets
(`outputs/optical-flow/features/<video_id>.parquet`).

Key design properties:
  1. Causal chunk-size-invariant `OnlineTankCalibrator`: updates tank area,
     kinematic, cancellation, and tangentiality scales on fixed 300-frame (10 s)
     ticks so `X = 2000, 3000, 10000` streaming and full-video runs produce
     bit-for-bit identical normalized inputs.
  2. O(N) `np.cumsum` multi-scale window features across biological scales
     `0.5, 1.0, 2.0, 4.0, 8.0, 16.0 s` (centered, max lookahead = 240 frames = 8 s)
     with active-frame conditional means unaffected by zero-flow pause frames.
  3. Asymmetric left `[t-H, t]` vs right `[t, t+H]` half-windows (`2, 4, 8 s`)
     providing `pause_bridge` and `pause_locked_bridge` across mid-bout coasting pauses.
  4. Stratified 10-Hz hard-negative sampler retaining active confounder bursts and
     pre/post boundary-shoulder negatives across every training tank.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class CalibratorConfig:
    tick_frames: int = 300          # Fixed 10 s update tick (chunk-size invariant)
    min_active_px: int = 12         # Active pixel threshold at downsample=3.0
    sample_stride: int = 3          # Subsample active frames entering ring buffer
    max_buffer_samples: int = 6000  # ~10 min of active motion
    prior_n0: float = 150.0         # ~5 s pseudo-count shrinkage on cold start
    prior_act: float = 320.0
    prior_fg: float = 280.0
    prior_om: float = 0.0055
    prior_mag: float = 1.15
    prior_canc: float = 0.72
    prior_tan: float = 0.52


class OnlineTankCalibrator:
    """Chunk-size-invariant causal online calibrator for area, speed & cancellation."""

    def __init__(self, cfg: CalibratorConfig | None = None):
        self.cfg = cfg or CalibratorConfig()
        self.act_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)
        self.fg_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)
        self.om_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)
        self.mag_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)
        self.canc_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)
        self.tan_buf: deque[float] = deque(maxlen=self.cfg.max_buffer_samples)

        self.frames_seen = 0
        self.active_seen = 0
        self.cur_act_scale = self.cfg.prior_act
        self.cur_fg_scale = self.cfg.prior_fg
        self.cur_om_scale = self.cfg.prior_om
        self.cur_mag_scale = self.cfg.prior_mag
        self.cur_canc_scale = self.cfg.prior_canc
        self.cur_tan_scale = self.cfg.prior_tan

    def _recompute_scales(self) -> None:
        n_obs = float(len(self.act_buf) * self.cfg.sample_stride)
        if n_obs == 0:
            return
        n0 = self.cfg.prior_n0
        w_obs = n_obs / (n0 + n_obs)
        w_pri = 1.0 - w_obs

        act_med = float(np.median(np.fromiter(self.act_buf, dtype=np.float64)))
        self.cur_act_scale = max(12.0, w_pri * self.cfg.prior_act + w_obs * act_med)

        if self.fg_buf:
            fg_med = float(np.median(np.fromiter(self.fg_buf, dtype=np.float64)))
            self.cur_fg_scale = max(12.0, w_pri * self.cfg.prior_fg + w_obs * fg_med)
        else:
            self.cur_fg_scale = self.cur_act_scale

        if len(self.om_buf) >= 15:
            om_arr = np.fromiter(self.om_buf, dtype=np.float64)
            mag_arr = np.fromiter(self.mag_buf, dtype=np.float64)
            canc_arr = np.fromiter(self.canc_buf, dtype=np.float64)
            tan_arr = np.fromiter(self.tan_buf, dtype=np.float64)

            n_kin = float(len(self.om_buf) * self.cfg.sample_stride)
            wk = n_kin / (n0 + n_kin)
            self.cur_om_scale = max(1e-4, (1.0 - wk) * self.cfg.prior_om + wk * float(np.percentile(om_arr, 75)))
            self.cur_mag_scale = max(0.10, (1.0 - wk) * self.cfg.prior_mag + wk * float(np.median(mag_arr)))
            self.cur_canc_scale = float(np.clip((1.0 - wk) * self.cfg.prior_canc + wk * float(np.median(canc_arr)), 0.25, 0.95))
            self.cur_tan_scale = float(np.clip((1.0 - wk) * self.cfg.prior_tan + wk * float(np.median(tan_arr)), 0.20, 0.85))

    def process_df_chunk(self, df_chunk: pd.DataFrame) -> pd.DataFrame:
        """Annotate `df_chunk` with causal scale columns aligned to fixed 300-frame ticks."""
        n = len(df_chunk)
        if n == 0:
            return df_chunk.copy()

        act = df_chunk['activity'].values.astype(np.float64)
        fg = df_chunk['fg_area'].values.astype(np.float64) if 'fg_area' in df_chunk.columns else act
        n_blobs = (np.clip(df_chunk['n_blobs'].values.astype(np.float64), 1.0, None)
                   if 'n_blobs' in df_chunk.columns else np.ones(n))
        dom_om = np.abs(df_chunk['dom_rot_omega'].values.astype(np.float64)
                        if 'dom_rot_omega' in df_chunk.columns
                        else df_chunk['rot_omega'].values.astype(np.float64))
        mmag = np.clip(df_chunk['mean_mag'].values.astype(np.float64), 0.0, 50.0)
        dom_canc = (df_chunk['dom_cancel_ratio'].values.astype(np.float64)
                    if 'dom_cancel_ratio' in df_chunk.columns
                    else df_chunk['cancel_ratio'].values.astype(np.float64))
        tan_f = (df_chunk['tan_frac'].values.astype(np.float64)
                 if 'tan_frac' in df_chunk.columns else np.full(n, 0.5))

        act_s = np.empty(n, dtype=np.float64)
        fg_s = np.empty(n, dtype=np.float64)
        om_s = np.empty(n, dtype=np.float64)
        mag_s = np.empty(n, dtype=np.float64)
        canc_s = np.empty(n, dtype=np.float64)
        tan_s = np.empty(n, dtype=np.float64)

        tick = self.cfg.tick_frames
        min_px = float(self.cfg.min_active_px)
        s_stride = self.cfg.sample_stride

        idx = 0
        while idx < n:
            rem_to_tick = tick - (self.frames_seen % tick)
            step = min(rem_to_tick, n - idx)
            end_i = idx + step

            act_sub = act[idx:end_i]
            pos_rel = np.flatnonzero(act_sub >= min_px)
            n_pos = len(pos_rel)
            if n_pos > 0:
                first_m = (-self.active_seen) % s_stride
                sel_rel = pos_rel[first_m::s_stride]
                if len(sel_rel) > 0:
                    sel_abs = idx + sel_rel
                    self.act_buf.extend(act[sel_abs].tolist())
                    fg_ok = fg[sel_abs] >= min_px
                    if np.any(fg_ok):
                        fg_sel = sel_abs[fg_ok]
                        self.fg_buf.extend((fg[fg_sel] / n_blobs[fg_sel]).tolist())
                    kin_ok = act[sel_abs] >= (0.45 * self.cur_act_scale)
                    if np.any(kin_ok):
                        kin_sel = sel_abs[kin_ok]
                        self.om_buf.extend(dom_om[kin_sel].tolist())
                        self.mag_buf.extend(mmag[kin_sel].tolist())
                        self.canc_buf.extend(dom_canc[kin_sel].tolist())
                        self.tan_buf.extend(tan_f[kin_sel].tolist())
                self.active_seen += n_pos

            if self.frames_seen == 0 and len(self.act_buf) >= 10:
                self._recompute_scales()

            act_s[idx:end_i] = self.cur_act_scale
            fg_s[idx:end_i] = self.cur_fg_scale
            om_s[idx:end_i] = self.cur_om_scale
            mag_s[idx:end_i] = self.cur_mag_scale
            canc_s[idx:end_i] = self.cur_canc_scale
            tan_s[idx:end_i] = self.cur_tan_scale

            self.frames_seen += step
            if (self.frames_seen % tick) == 0:
                self._recompute_scales()
            idx = end_i

        out = df_chunk.copy()
        out['online_act_scale'] = act_s
        out['online_fg_scale'] = fg_s
        out['online_om_scale'] = om_s
        out['online_mag_scale'] = mag_s
        out['online_canc_scale'] = canc_s
        out['online_tan_scale'] = tan_s
        out['rel_activity'] = act / act_s
        out['rel_fg_area'] = fg / fg_s
        return out


# -----------------------------------------------------------------------------
# Fast O(N) cumulative-sum window primitives (exact, zero boundary shift)
# -----------------------------------------------------------------------------

def _box_sum_range(arr: np.ndarray, left_off: int, right_off: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum and valid-length over `[t + left_off, t + right_off)` clipped to `[0, n)`."""
    n = len(arr)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    idx = np.arange(n, dtype=np.int64)
    lo = np.clip(idx + left_off, 0, n)
    hi = np.clip(idx + right_off, 0, n)
    cnt = np.maximum(hi - lo, 1).astype(np.float64)
    return cs[hi] - cs[lo], cnt


def _box_mean_sym(arr: np.ndarray, win: int) -> np.ndarray:
    half_l = -(win // 2)
    half_r = win + half_l
    s, cnt = _box_sum_range(arr, half_l, half_r)
    return s / cnt


def _cond_mean_sym(val_times_mask: np.ndarray, mask: np.ndarray,
                   win: int, prior_floor: float = 1.0) -> np.ndarray:
    half_l = -(win // 2)
    half_r = win + half_l
    s_num, _ = _box_sum_range(val_times_mask, half_l, half_r)
    s_den, _ = _box_sum_range(mask, half_l, half_r)
    return s_num / np.maximum(s_den, prior_floor)


def _cond_mean_range(val_times_mask: np.ndarray, mask: np.ndarray,
                     left_off: int, right_off: int, prior_floor: float = 1.0) -> np.ndarray:
    s_num, _ = _box_sum_range(val_times_mask, left_off, right_off)
    s_den, _ = _box_sum_range(mask, left_off, right_off)
    return s_num / np.maximum(s_den, prior_floor)


def _cond_std_2d_sym(x: np.ndarray, y: np.ndarray, mask: np.ndarray, win: int) -> np.ndarray:
    """Active-conditional spatial spread `hypot(std(x), std(y))` over centered `win`."""
    half_l = -(win // 2)
    half_r = win + half_l
    s_m, _ = _box_sum_range(mask, half_l, half_r)
    denom = np.maximum(s_m, 2.0)
    sx, _ = _box_sum_range(x * mask, half_l, half_r)
    sy, _ = _box_sum_range(y * mask, half_l, half_r)
    sx2, _ = _box_sum_range((x * x) * mask, half_l, half_r)
    sy2, _ = _box_sum_range((y * y) * mask, half_l, half_r)
    mx = sx / denom
    my = sy / denom
    vx = np.maximum(0.0, sx2 / denom - mx * mx)
    vy = np.maximum(0.0, sy2 / denom - my * my)
    spread = np.sqrt(vx + vy)
    return np.where(s_m >= 3.0, spread, 0.0)


CENTERED_SCALES_S: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
ASYM_SCALES_S: tuple[float, ...] = (2.0, 4.0, 8.0)
MAX_HALO_FRAMES: int = 260  # >= 8.0 s (240 frames) max lookahead/lookback


def build_multiscale_features(df_in: pd.DataFrame,
                              fps: float = 30.0,
                              keep_nan_for_trees: bool = True
                              ) -> tuple[np.ndarray, list[str]]:
    """Build 98 tank-calibrated multi-scale + pause-bridging features in O(N) time."""
    n = len(df_in)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), []

    if 'online_act_scale' not in df_in.columns or 'online_canc_scale' not in df_in.columns:
        df = OnlineTankCalibrator().process_df_chunk(df_in)
    else:
        df = df_in

    act = df['activity'].values.astype(np.float64)
    dom_act = df['dom_activity'].values.astype(np.float64) if 'dom_activity' in df.columns else act
    fg = df['fg_area'].values.astype(np.float64) if 'fg_area' in df.columns else act
    om = df['rot_omega'].values.astype(np.float64)
    dom_om = df['dom_rot_omega'].values.astype(np.float64) if 'dom_rot_omega' in df.columns else om

    act_s = np.maximum(df['online_act_scale'].values.astype(np.float64), 12.0)
    fg_s = np.maximum(df['online_fg_scale'].values.astype(np.float64), 12.0)
    om_s = np.maximum(df['online_om_scale'].values.astype(np.float64), 1e-4)
    mag_s = np.maximum(df['online_mag_scale'].values.astype(np.float64), 0.10)
    canc_s = df['online_canc_scale'].values.astype(np.float64)
    tan_s = df['online_tan_scale'].values.astype(np.float64)

    len_s = np.maximum(np.sqrt(act_s), 4.0)
    log_len_s = np.log(len_s)

    rel_act = np.clip(act / act_s, 0.0, 10.0)
    rel_dom_act = np.clip(dom_act / act_s, 0.0, 10.0)
    rel_fg = np.clip(fg / fg_s, 0.0, 12.0)
    dom_share = np.where(act >= 8.0, np.clip(dom_act / np.maximum(act, 1.0), 0.0, 1.0), np.nan)

    is_act = (rel_act >= 0.22).astype(np.float64)
    is_dom_act = (rel_dom_act >= 0.20).astype(np.float64)

    log_abs_om = np.log1p(np.clip(np.abs(om) / om_s, 0.0, 25.0))
    log_abs_dom_om = np.log1p(np.clip(np.abs(dom_om) / om_s, 0.0, 25.0))
    raw_mmag = np.clip(df['mean_mag'].values.astype(np.float64), 0.0, 50.0)
    raw_tmag = np.clip(df['trans_mag'].values.astype(np.float64), 0.0, 50.0)
    norm_mmag = np.log1p(np.clip(raw_mmag / mag_s, 0.0, 15.0))
    norm_tmag = np.log1p(np.clip(raw_tmag / mag_s, 0.0, 15.0))

    raw_canc = df['cancel_ratio'].values.astype(np.float64)
    raw_dom_canc = df['dom_cancel_ratio'].values.astype(np.float64) if 'dom_cancel_ratio' in df.columns else raw_canc
    raw_tan = np.clip(df['tan_frac'].values.astype(np.float64), 0.0, 1.0)
    r_mean = df['r_mean'].values.astype(np.float64)
    r_cv = df['r_cv'].values.astype(np.float64)

    canc_drop = np.where(is_dom_act > 0.5, canc_s - raw_dom_canc, np.nan)
    glob_canc_drop = np.where(is_act > 0.5, canc_s - raw_canc, np.nan)
    tan_gain = np.where(is_act > 0.5, raw_tan - tan_s, np.nan)
    r_norm = np.where(is_act > 0.5, np.clip(r_mean / len_s, 0.0, 6.0), np.nan)
    r_tight = np.where(is_act > 0.5, 1.0 / (1.0 + np.clip(r_cv, 0.0, 10.0)), np.nan)

    canc_drop_m = np.nan_to_num(canc_drop, nan=0.0) * is_dom_act
    tan_gain_m = np.nan_to_num(tan_gain, nan=0.0) * is_act
    dom_om_m = log_abs_dom_om * is_dom_act
    r_norm_m = np.nan_to_num(r_norm, nan=0.0) * is_act
    dom_share_m = np.nan_to_num(dom_share, nan=0.0) * is_act

    aspect = np.where(fg >= 12.0, np.clip(df['bbox_aspect'].values.astype(np.float64), 0.0, 1.0), np.nan)
    n_blobs = np.clip(df['n_blobs'].values.astype(np.float64), 0.0, 10.0)
    b2_ratio = np.where(n_blobs >= 2, np.clip(df['blob2_area_ratio'].values.astype(np.float64), 0.0, 1.0), np.nan)

    bdist = df['blob2_dist'].values.astype(np.float64)
    bdist_norm = np.where(np.isfinite(bdist) & (n_blobs >= 2), np.clip(bdist / len_s, 0.0, 15.0), np.nan)

    b2_r_clean = np.nan_to_num(b2_ratio, nan=0.0)
    size_gate = np.clip((b2_r_clean - 0.12) / 0.25, 0.0, 1.0)
    raw_prox = np.where(np.isfinite(bdist), np.exp(-np.clip(bdist, 0.0, 500.0) / (2.2 * len_s)), 0.0)
    valid_pair_prox = raw_prox * size_gate

    merged_pair_score = np.exp(-0.5 * ((rel_fg - 1.95) / 0.65) ** 2) * np.nan_to_num(aspect, nan=0.5)

    c2 = df['blob2_cos2'].values.astype(np.float64)
    s2 = df['blob2_sin2'].values.astype(np.float64)
    c2_p = np.r_[np.nan, c2[:-1]]
    s2_p = np.r_[np.nan, s2[:-1]]
    d2th = np.abs(np.arctan2(s2 * c2_p - c2 * s2_p, c2 * c2_p + s2 * s2_p)) * 0.5
    ok_orb = np.isfinite(d2th) & np.isfinite(bdist) & (bdist <= 3.5 * len_s) & (b2_r_clean >= 0.18)
    blob_orb = np.where(ok_orb, d2th, 0.0)

    sg_glob_m = np.sign(om) * is_act
    sg_dom_m = np.sign(dom_om) * is_dom_act
    signed_dom_rad = np.clip(dom_om, -0.12, 0.12) * is_dom_act

    cx_raw = np.nan_to_num(df['cx'].values.astype(np.float64), nan=0.0)
    cy_raw = np.nan_to_num(df['cy'].values.astype(np.float64), nan=0.0)
    cx_valid = (np.isfinite(df['cx'].values) & (is_act > 0.5)).astype(np.float64)

    feats: dict[str, np.ndarray] = dict(
        log_len_scale=log_len_s,
        rel_act=rel_act,
        rel_dom_act=rel_dom_act,
        rel_fg=rel_fg,
        dom_share=dom_share,
        is_act=is_act,
        log_abs_om=log_abs_om,
        log_abs_dom_om=log_abs_dom_om,
        norm_mmag=norm_mmag,
        norm_tmag=norm_tmag,
        raw_dom_canc=np.where(is_dom_act > 0.5, raw_dom_canc, np.nan),
        canc_drop=canc_drop,
        glob_canc_drop=glob_canc_drop,
        tan_gain=tan_gain,
        r_norm=r_norm,
        r_tight=r_tight,
        bbox_aspect=aspect,
        n_blobs=n_blobs,
        b2_ratio=b2_ratio,
        bdist_norm=bdist_norm,
        valid_pair_prox=valid_pair_prox,
        merged_pair_score=merged_pair_score,
        blob_orb=blob_orb,
    )

    om_by_scale: dict[float, np.ndarray] = {}

    # 1. Centered multi-scale features: 0.5, 1.0, 2.0, 4.0, 8.0, 16.0 s
    for ws in CENTERED_SCALES_S:
        win = max(3, int(round(ws * fps)))
        tag = f'{ws:.1f}s'.replace('.', 'p')
        min_act_f = max(2.0, 0.12 * win)

        abs_sg_dom_cond = np.abs(_cond_mean_sym(sg_dom_m, is_dom_act, win, prior_floor=min_act_f))
        abs_sg_glob_cond = np.abs(_cond_mean_sym(sg_glob_m, is_act, win, prior_floor=min_act_f))
        net_revs = np.abs(_box_sum_range(signed_dom_rad, -(win // 2), win - (win // 2))[0]) / (2.0 * np.pi)

        om_cond = _cond_mean_sym(dom_om_m, is_dom_act, win, prior_floor=2.0)
        canc_cond = _cond_mean_sym(canc_drop_m, is_dom_act, win, prior_floor=2.0)
        tan_cond = _cond_mean_sym(tan_gain_m, is_act, win, prior_floor=2.0)
        rnorm_cond = _cond_mean_sym(r_norm_m, is_act, win, prior_floor=2.0)
        dshare_cond = _cond_mean_sym(dom_share_m, is_act, win, prior_floor=2.0)

        act_frac = _box_mean_sym(is_act, win)
        rel_act_m = _box_mean_sym(rel_dom_act, win)
        rel_fg_m = _box_mean_sym(rel_fg, win)
        vprox_m = _box_mean_sym(valid_pair_prox, win)
        mpair_m = _box_mean_sym(merged_pair_score, win)
        drift_n = np.clip(_cond_std_2d_sym(cx_raw, cy_raw, cx_valid, win) / len_s, 0.0, 8.0)

        orbit_q = abs_sg_dom_cond * np.clip(canc_cond + 0.15, 0.0, 1.0) * np.sqrt(np.clip(act_frac, 0.0, 1.0))

        feats[f'sg_dom_{tag}'] = abs_sg_dom_cond
        feats[f'sg_glob_{tag}'] = abs_sg_glob_cond
        feats[f'revs_{tag}'] = net_revs
        feats[f'om_{tag}'] = om_cond
        feats[f'canc_{tag}'] = canc_cond
        feats[f'tan_{tag}'] = tan_cond
        feats[f'rnorm_{tag}'] = rnorm_cond
        feats[f'dshare_{tag}'] = dshare_cond
        feats[f'actf_{tag}'] = act_frac
        feats[f'ract_{tag}'] = rel_act_m
        feats[f'rfg_{tag}'] = rel_fg_m
        feats[f'vprox_{tag}'] = vprox_m
        feats[f'mpair_{tag}'] = mpair_m
        feats[f'drift_{tag}'] = drift_n
        feats[f'orbq_{tag}'] = orbit_q
        om_by_scale[ws] = om_cond

    feats['spike_0p5_4s'] = om_by_scale[0.5] / (om_by_scale[4.0] + 0.15)
    feats['spike_1p0_8s'] = om_by_scale[1.0] / (om_by_scale[8.0] + 0.15)

    # 2. Asymmetric Left `[t-H, t]` vs Right `[t, t+H]` half-window features (`2, 4, 8 s`)
    for hs in ASYM_SCALES_S:
        hwin = max(6, int(round(hs * fps)))
        htag = f'{hs:.0f}s'
        min_hf = max(2.0, 0.12 * hwin)

        l_sg = _cond_mean_range(sg_dom_m, is_dom_act, -hwin, 1, prior_floor=min_hf)
        r_sg = _cond_mean_range(sg_dom_m, is_dom_act, 0, hwin + 1, prior_floor=min_hf)

        l_revs = _box_sum_range(signed_dom_rad, -hwin, 1)[0] / (2.0 * np.pi)
        r_revs = _box_sum_range(signed_dom_rad, 0, hwin + 1)[0] / (2.0 * np.pi)

        same_dir = (l_sg * r_sg > 0.0).astype(np.float64)
        pause_bridge = same_dir * np.minimum(np.abs(l_sg), np.abs(r_sg))
        rev_bridge = (l_revs * r_revs > 0.0).astype(np.float64) * np.minimum(np.abs(l_revs), np.abs(r_revs))

        lr_diff = np.abs(l_sg) - np.abs(r_sg)
        lr_asym = np.abs(lr_diff) / (np.abs(l_sg) + np.abs(r_sg) + 0.10)

        l_cnt = _box_sum_range(cx_valid, -hwin, 1)[0]
        r_cnt = _box_sum_range(cx_valid, 0, hwin + 1)[0]
        l_cx = _box_sum_range(cx_raw * cx_valid, -hwin, 1)[0] / np.maximum(l_cnt, 1.0)
        l_cy = _box_sum_range(cy_raw * cx_valid, -hwin, 1)[0] / np.maximum(l_cnt, 1.0)
        r_cx = _box_sum_range(cx_raw * cx_valid, 0, hwin + 1)[0] / np.maximum(r_cnt, 1.0)
        r_cy = _box_sum_range(cy_raw * cx_valid, 0, hwin + 1)[0] / np.maximum(r_cnt, 1.0)
        lr_dist = np.hypot(r_cx - l_cx, r_cy - l_cy) / len_s
        center_lock = np.where((l_cnt >= 3.0) & (r_cnt >= 3.0),
                               np.exp(-np.clip(lr_dist, 0.0, 20.0) / 2.0),
                               0.0)

        feats[f'l_abs_sg_{htag}'] = np.abs(l_sg)
        feats[f'r_abs_sg_{htag}'] = np.abs(r_sg)
        feats[f'pause_bridge_{htag}'] = pause_bridge
        feats[f'rev_bridge_{htag}'] = rev_bridge
        feats[f'lr_diff_{htag}'] = lr_diff
        feats[f'lr_asym_{htag}'] = lr_asym
        feats[f'center_lock_{htag}'] = center_lock
        feats[f'pause_locked_bridge_{htag}'] = pause_bridge * center_lock

    names = list(feats.keys())
    mat = np.column_stack([feats[k] for k in names]).astype(np.float32)
    if keep_nan_for_trees:
        mat = np.where(np.isposinf(mat) | np.isneginf(mat), np.nan, mat)
    else:
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, names


# -----------------------------------------------------------------------------
# Stateful streaming wrapper for `X = 2000, 3000, 10000` real-time chunks
# -----------------------------------------------------------------------------

class StreamingMultiscaleFeatureBuffer:
    """Exact halo-buffered feature extractor invariant to chunk size `X`."""

    def __init__(self, fps: float = 30.0, halo_frames: int = MAX_HALO_FRAMES,
                 keep_nan_for_trees: bool = True):
        self.fps = float(fps)
        self.halo = int(halo_frames)
        self.keep_nan = bool(keep_nan_for_trees)
        self.calibrator = OnlineTankCalibrator()
        self.pending_df: pd.DataFrame | None = None
        self._next_emit_offset: int = 0
        self.emitted_count = 0

    def push_chunk(self, df_raw_chunk: pd.DataFrame, flush: bool = False
                   ) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        df_cal = self.calibrator.process_df_chunk(df_raw_chunk)
        if self.pending_df is None or len(self.pending_df) == 0:
            buf = df_cal.reset_index(drop=True)
            emit_start = 0
        else:
            buf = pd.concat([self.pending_df, df_cal], ignore_index=True)
            emit_start = self._next_emit_offset

        total_b = len(buf)
        emit_end = total_b if flush else max(emit_start, total_b - self.halo)
        if emit_end <= emit_start:
            if self.pending_df is None:
                self._next_emit_offset = 0
            self.pending_df = buf
            return buf.iloc[0:0].copy(), np.zeros((0, 0), dtype=np.float32), []

        x_full, names = build_multiscale_features(buf, fps=self.fps, keep_nan_for_trees=self.keep_nan)
        df_out = buf.iloc[emit_start:emit_end].reset_index(drop=True)
        x_out = x_full[emit_start:emit_end]

        if flush:
            self.pending_df = None
            self._next_emit_offset = 0
        else:
            keep_from = max(0, emit_end - self.halo)
            self.pending_df = buf.iloc[keep_from:].reset_index(drop=True)
            self._next_emit_offset = emit_end - keep_from
        self.emitted_count += len(df_out)
        return df_out, x_out, names


# -----------------------------------------------------------------------------
# Targets, 10-Hz Canonicalization & Stratified Hard-Negative Sampling
# -----------------------------------------------------------------------------

def canonicalize_x_10hz(x_raw_10hz: np.ndarray,
                        nan_mask_10hz: np.ndarray | None = None) -> np.ndarray:
    """Ensure identical float16-quantized float32 representation in batch & streaming."""
    if nan_mask_10hz is not None:
        arr = x_raw_10hz.astype(np.float16).astype(np.float32)
        return np.where(nan_mask_10hz > 0, np.nan, arr)
    is_na = np.isnan(x_raw_10hz) | np.isinf(x_raw_10hz)
    clean = np.nan_to_num(x_raw_10hz, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16).astype(np.float32)
    return np.where(is_na, np.nan, clean)


def select_local_4s_feature_indices(feat_names: list[str]) -> np.ndarray:
    """Select strictly <= 4.0 s local features (excludes 8s & 16s smearing scales)."""
    keep = [
        i for i, fn in enumerate(feat_names)
        if ('8p0s' not in fn) and ('16p0s' not in fn) and ('_8s' not in fn)
    ]
    return np.asarray(keep, dtype=np.int64)


def build_frame_targets(frames: np.ndarray, gts: list[dict]) -> dict[str, np.ndarray]:
    """Build binary `y_hard` and scaled boundary distance `dist_boundary` arrays."""
    n = len(frames)
    y_hard = np.zeros(n, dtype=np.int32)
    dist_bnd = np.full(n, 1e6, dtype=np.float32)
    f_arr = frames.astype(np.int64)
    for g in gts:
        s = int(g['start_frame'])
        e = int(g['end_frame'])
        dur = max(20.0, float(e - s + 1))
        scale = max(1.0, 100.0 / dur)
        y_hard[(f_arr >= s) & (f_arr <= e)] = 1
        d_s = np.abs(f_arr - s).astype(np.float32) * scale
        d_e = np.abs(f_arr - e).astype(np.float32) * scale
        dist_bnd = np.minimum(dist_bnd, np.minimum(d_s, d_e))
    return dict(y_hard=y_hard, dist_boundary=dist_bnd)


def boundary_sample_weights(dist_boundary: np.ndarray,
                            mode: str = 'soft_ramp',
                            k_frames: int = 15,
                            w_min: float = 0.15) -> np.ndarray:
    if mode == 'uniform' or k_frames <= 0:
        return np.ones(len(dist_boundary), dtype=np.float32)
    if mode == 'soft_ramp':
        ramp = np.clip(dist_boundary / float(k_frames), float(w_min), 1.0)
        return np.where(dist_boundary <= float(k_frames), ramp, 1.0).astype(np.float32)
    raise ValueError(f'Unknown boundary mode: {mode!r}')


def sample_10hz_lgbm_indices(x_10: np.ndarray,
                             frames_10: np.ndarray,
                             gts: list[dict],
                             feat_names: list[str],
                             min_neg_rows: int = 65000,
                             neg_pos_mult: float = 6.5,
                             seed: int = 42) -> dict[str, np.ndarray]:
    """Stratified 10-Hz positive + boundary-shoulder + active hard/med + easy negative indices."""
    n = len(frames_10)
    rng = np.random.default_rng(seed)
    t_dict = build_frame_targets(frames_10, gts)
    y = t_dict['y_hard']
    dist_b = t_dict['dist_boundary']

    pos_idx = np.flatnonzero(y == 1)

    guard_f = 24
    shld_f = 225
    near_gt = np.zeros(n, dtype=bool)
    shld_m = np.zeros(n, dtype=bool)
    for g in gts:
        s, e = int(g['start_frame']), int(g['end_frame'])
        near_gt |= (frames_10 >= s - guard_f) & (frames_10 <= e + guard_f)
        shld_m |= ((frames_10 >= s - shld_f) & (frames_10 < s - guard_f))
        shld_m |= ((frames_10 > e + guard_f) & (frames_10 <= e + shld_f))
    shld_m &= (~near_gt) & (y == 0)
    shld_idx = np.flatnonzero(shld_m)

    cand = np.flatnonzero((~near_gt) & (~shld_m) & (y == 0))
    i_ra = feat_names.index('rel_act')
    i_om = feat_names.index('log_abs_dom_om')
    i_cd = feat_names.index('canc_drop')
    i_vp = feat_names.index('valid_pair_prox')

    ra = np.nan_to_num(x_10[cand, i_ra], nan=0.0)
    act_m = ra >= 0.25
    easy_pool = cand[~act_m]
    act_pool = cand[act_m]

    om_v = np.nan_to_num(x_10[act_pool, i_om], nan=0.0)
    cd_v = np.clip(np.nan_to_num(x_10[act_pool, i_cd], nan=0.0), -0.2, 0.8)
    vp_v = np.nan_to_num(x_10[act_pool, i_vp], nan=0.0)
    hardness = np.expm1(np.clip(om_v, 0.0, 3.0)) * (1.0 + 2.0 * np.maximum(cd_v, 0.0)) + 1.2 * vp_v

    n_neg_want = int(np.clip(round(neg_pos_mult * max(len(pos_idx), 2000)), int(min_neg_rows), 105000))
    n_rem = max(3000, n_neg_want - len(shld_idx))
    n_hard = int(round(0.60 * n_rem))
    n_med = int(round(0.25 * n_rem))
    n_easy = max(1000, n_rem - n_hard - n_med)

    if len(act_pool) > 0:
        order = np.argsort(-hardness)
        top_cut = min(len(order), max(n_hard, int(len(order) * 0.30)))
        h_cands = act_pool[order[:top_cut]]
        m_cands = act_pool[order[top_cut:]]
        if len(h_cands) <= n_hard:
            p_hard = h_cands
        else:
            k_det = int(round(0.65 * n_hard))
            rest = h_cands[k_det:]
            sel = rng.choice(len(rest), size=n_hard - k_det, replace=False)
            p_hard = np.concatenate([h_cands[:k_det], rest[np.sort(sel)]])
        if len(m_cands) <= n_med:
            p_med = m_cands
        else:
            sel = rng.choice(len(m_cands), size=n_med, replace=False)
            p_med = m_cands[np.sort(sel)]
    else:
        p_hard = np.empty(0, dtype=np.int64)
        p_med = np.empty(0, dtype=np.int64)

    if len(easy_pool) <= n_easy:
        p_easy = easy_pool
    else:
        sel = rng.choice(len(easy_pool), size=n_easy, replace=False)
        p_easy = easy_pool[np.sort(sel)]

    all_idx = np.unique(np.concatenate([pos_idx, shld_idx, p_hard, p_med, p_easy]))
    return dict(indices=all_idx, y_hard=y, dist_boundary=dist_b)
