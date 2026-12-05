"""Dense optical-flow + MOG2 foreground features for circling detection (Method A).

Supports two ROI modes on the center-cropped, downsampled frame:
  - 'bbox' (default): Adaptive MOG2 + frame-difference foreground detector builds
    padded ROI boxes around moving fish; Farneback runs only inside those boxes
    and aggregates active-flow features in global cropped-frame coordinates.
  - 'full': Legacy full-frame Farneback across the entire center-cropped frame.

Per-frame features saved per clip:
  Core flow features:
    rot_orb      : sum of (r x v) over active pixels, about the activity centroid
                   (> 0 => CW on screen, < 0 => CCW).
    rot_omega    : best-fit angular velocity = rot_orb / (sum(r^2) + eps).
    rot_sum      : signed sum of pixel-wise curl (computed only if compute_curl=True).
    rot_abs      : abs sum of pixel-wise curl (computed only if compute_curl=True).
    trans_x, trans_y : components of the mean active-pixel flow vector.
    trans_mag    : |mean flow vector| inside activity mask (bulk translation).
    mean_mag     : mean |flow| inside activity mask (total motion speed).
    cancel_ratio : trans_mag / (mean_mag + eps) in [0, 1]; near 0 for anti-parallel
                   pair circling, near 1 for unidirectional swimming/chasing.
    r_mean       : flow-mag-weighted mean radius about (cx, cy).
    r_cv         : flow-mag-weighted radial std / (r_mean + eps).
    tan_frac     : tangential kinetic energy fraction sum(v_theta^2) / sum(|v|^2).
    activity     : number of active pixels (|flow| > mag_thr).
    cx, cy       : activity centroid in global (downsampled, cropped) coords.

  MOG2 foreground geometry features:
    fg_area          : total pixel area of valid foreground blobs.
    bbox_aspect      : min(w, h) / max(w, h) of primary foreground box in [0, 1].
    n_blobs          : count of valid foreground blobs (area >= min_blob_area).
    blob2_area_ratio : area_2 / area_1 when n_blobs >= 2 else 0.0.
    blob2_dist       : centroid distance between top-2 blobs (NaN if n_blobs < 2).
    blob2_cos2       : cos(2 * theta) of top-2 blob axis, swap-invariant (NaN if < 2).
    blob2_sin2       : sin(2 * theta) of top-2 blob axis, swap-invariant (NaN if < 2).
    roi_px_frac      : fraction of cropped frame pixels evaluated by Farneback.

  Unsupervised per-video area-calibrated columns (added by calibrate_flow_df):
    rel_activity : activity / video_active_p50_activity
    rel_fg_area  : fg_area / video_single_blob_p50_fg_area

Sign convention: image coords have y pointing DOWN, so for r = (rx, ry) and
v = (u, v), the quantity (rx*v - ry*u) is positive for CW-on-screen rotation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Spatial crop utility
# -----------------------------------------------------------------------------

def center_crop(img: np.ndarray, crop_frac: float) -> np.ndarray:
    """Crop `crop_frac` fraction off each side. crop_frac=0.1 keeps center 80%.

    Excludes tank-wall fixtures and reflections at the frame boundary.
    """
    if crop_frac <= 0:
        return img
    h, w = img.shape[:2]
    dw = int(w * crop_frac)
    dh = int(h * crop_frac)
    return img[dh:h - dh, dw:w - dw]


# -----------------------------------------------------------------------------
# Flow + optional curl
# -----------------------------------------------------------------------------

def farneback_params_for_downsample(downsample: float) -> dict:
    """Return resolution-matched Farneback parameters for `downsample`."""
    if downsample >= 2.8:
        return dict(pyr_scale=0.5, levels=2, winsize=11, iters=3,
                    poly_n=5, poly_sigma=1.1)
    return dict(pyr_scale=0.5, levels=3, winsize=15, iters=3,
                poly_n=5, poly_sigma=1.2)


def assert_consistent_extractions(parquet_paths: list[Path]) -> dict:
    """Verify all flow parquets in an experiment share identical extraction settings.

    Reads `<stem>.calibration.json` next to each parquet and raises ValueError
    if `downsample`, `crop_frac`, `frame_stride`, `roi_mode`, or `fb_params`
    differ across any videos in the set. Returns the shared config dict.
    """
    keys = ('downsample', 'crop_frac', 'frame_stride', 'roi_mode', 'fb_params')
    ref_sig = None
    ref_path = None
    for p in parquet_paths:
        p = Path(p)
        cal_path = p.with_suffix('.calibration.json')
        if not cal_path.exists():
            raise FileNotFoundError(
                f'Missing calibration metadata {cal_path} required for consistency check'
            )
        cal = json.loads(cal_path.read_text())
        sig = {k: cal.get(k) for k in keys}
        if ref_sig is None:
            ref_sig = sig
            ref_path = p
        elif sig != ref_sig:
            raise ValueError(
                f'Inconsistent flow extraction config between {ref_path.name} '
                f'({ref_sig}) and {p.name} ({sig})'
            )
    return ref_sig or {}


def farneback_flow(prev_gray: np.ndarray, cur_gray: np.ndarray,
                   pyr_scale: float = 0.5, levels: int = 3,
                   winsize: int = 15, iters: int = 3,
                   poly_n: int = 5, poly_sigma: float = 1.2) -> np.ndarray:
    """Dense Farneback flow. Returns (H, W, 2) with (u=dx, v=dy)."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray, cur_gray, None,
        pyr_scale, levels, winsize, iters, poly_n, poly_sigma, 0,
    )


def flow_curl(flow: np.ndarray) -> np.ndarray:
    """Signed curl field, sign-corrected so CW on screen => positive."""
    u, v = flow[..., 0], flow[..., 1]
    du_dy, _ = np.gradient(u)
    _, dv_dx = np.gradient(v)
    raw = dv_dx - du_dy
    return -raw


# -----------------------------------------------------------------------------
# MOG2 + frame-diff ROI tracker
# -----------------------------------------------------------------------------

def _merge_overlapping_boxes(boxes: list[tuple[int, int, int, int]]
                             ) -> list[tuple[int, int, int, int]]:
    """Iteratively merge overlapping or touching (x0, y0, x1, y1) boxes."""
    if len(boxes) <= 1:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = merged[j]
                if not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0):
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    used[j] = True
                    changed = True
            out.append((ax0, ay0, ax1, ay1))
        merged = out
    return merged


class MOG2RoiTracker:
    """Adaptive foreground ROI + blob geometry extractor.

    Combines slow-learning MOG2 background subtraction with an instantaneous
    frame-difference mask so stationary multi-minute bower-circling bouts are
    never absorbed into the background and brief coasting pauses stay covered.
    """

    def __init__(self,
                 history: int = 500,
                 var_threshold: float = 16.0,
                 mog2_lr: float = 5e-4,
                 warmup_frames: int = 30,
                 diff_thr: int = 7,
                 min_blob_area: int = 25,
                 roi_pad_frac: float = 0.20,
                 roi_min_pad: int = 28,
                 pair_merge_dist: float = 120.0,
                 min_cand_area: int = 40,
                 hold_frames: int = 30,
                 max_blobs: int = 8):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False
        )
        self.mog2_lr = mog2_lr
        self.warmup_frames = warmup_frames
        self.diff_thr = diff_thr
        self.min_blob_area = max(4, int(min_blob_area))
        self.roi_pad_frac = roi_pad_frac
        self.roi_min_pad = max(16, int(roi_min_pad))
        self.pair_merge_dist = float(pair_merge_dist)
        self.min_cand_area = max(6, int(min_cand_area))
        self.hold_frames = max(0, int(hold_frames))
        self.max_blobs = max_blobs

        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        self.step = 0
        self.last_boxes: list[tuple[int, int, int, int]] = []
        self.hold_left = 0

    def update(self, gray: np.ndarray,
               prev_gray: np.ndarray | None
               ) -> tuple[list[tuple[int, int, int, int]], dict, float]:
        """Update background model and return (roi_boxes, fg_geom_dict, mean_diff)."""
        h, w = gray.shape[:2]
        frame_area = float(h * w)

        if prev_gray is not None:
            diff_abs = cv2.absdiff(gray, prev_gray)
            mean_diff = float(diff_abs.mean())
            diff_bin = (diff_abs >= self.diff_thr).astype(np.uint8) * 255
            diff_clean = cv2.morphologyEx(diff_bin, cv2.MORPH_OPEN, self._k3)
            diff_clean = cv2.morphologyEx(diff_clean, cv2.MORPH_CLOSE, self._k5)
        else:
            mean_diff = 0.0
            diff_clean = np.zeros_like(gray, dtype=np.uint8)

        if self.step < self.warmup_frames:
            self.mog2.apply(gray, learningRate=0.05)
            fg_mask = diff_clean
        else:
            # Guard against sudden global illumination flicker (>50% diff)
            diff_frac = float((diff_clean > 0).sum()) / frame_area
            lr = 0.02 if diff_frac > 0.50 else self.mog2_lr
            mog_raw = self.mog2.apply(gray, learningRate=lr)
            mog_clean = cv2.morphologyEx(mog_raw, cv2.MORPH_OPEN, self._k3)
            mog_clean = cv2.morphologyEx(mog_clean, cv2.MORPH_CLOSE, self._k7)
            fg_mask = cv2.bitwise_or(mog_clean, diff_clean)

        self.step += 1

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
            fg_mask, connectivity=8
        )
        # Filter valid foreground blobs (skip background label 0)
        valid = []
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= self.min_blob_area:
                bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                by = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                cx_b = float(centroids[lbl, 0])
                cy_b = float(centroids[lbl, 1])
                valid.append((area, bx, by, bw, bh, cx_b, cy_b))

        valid.sort(key=lambda item: -item[0])
        n_blobs = len(valid)
        fg_area = int(sum(v[0] for v in valid))

        if n_blobs == 0:
            geom = dict(
                fg_area=0,
                bbox_aspect=0.0,
                n_blobs=0,
                blob2_area_ratio=0.0,
                blob2_dist=np.nan,
                blob2_cos2=np.nan,
                blob2_sin2=np.nan,
            )
            if self.hold_left > 0 and self.last_boxes:
                self.hold_left -= 1
                return self.last_boxes, geom, mean_diff
            return [], geom, mean_diff

        # Primary footprint & closest-pair blob geometry (tanks hold ~5-8 fish,
        # so the closest pair of blobs is more informative than the 2 largest).
        _, _, _, bw1, bh1, _, _ = valid[0]
        cand = [v for v in valid[:self.max_blobs] if v[0] >= self.min_cand_area]
        if len(cand) < 2:
            cand = valid[:self.max_blobs]
        if len(cand) >= 2:
            best_pair = None
            best_d2 = float('inf')
            for i in range(len(cand)):
                for j in range(i + 1, len(cand)):
                    dx_ij = cand[j][5] - cand[i][5]
                    dy_ij = cand[j][6] - cand[i][6]
                    d2_ij = dx_ij * dx_ij + dy_ij * dy_ij
                    if d2_ij < best_d2:
                        best_d2 = d2_ij
                        best_pair = (cand[i], cand[j], dx_ij, dy_ij)
            p1, p2, dx, dy = best_pair
            a_hi = float(max(p1[0], p2[0]))
            a_lo = float(min(p1[0], p2[0]))
            dist = float(np.sqrt(best_d2))
            if best_d2 > 1e-6:
                cos2 = float((dx * dx - dy * dy) / best_d2)
                sin2 = float((2.0 * dx * dy) / best_d2)
            else:
                cos2, sin2 = 1.0, 0.0
            area_ratio = float(a_lo / (a_hi + 1e-6))
            if dist <= self.pair_merge_dist:
                ux0 = min(p1[1], p2[1])
                uy0 = min(p1[2], p2[2])
                ux1 = max(p1[1] + p1[3], p2[1] + p2[3])
                uy1 = max(p1[2] + p1[4], p2[2] + p2[4])
                uw, uh = max(1, ux1 - ux0), max(1, uy1 - uy0)
                aspect = float(min(uw, uh) / max(uw, uh))
            else:
                aspect = float(min(bw1, bh1) / max(bw1, bh1, 1))
        else:
            aspect = float(min(bw1, bh1) / max(bw1, bh1, 1))
            area_ratio = 0.0
            dist = np.nan
            cos2 = np.nan
            sin2 = np.nan

        geom = dict(
            fg_area=fg_area,
            bbox_aspect=aspect,
            n_blobs=n_blobs,
            blob2_area_ratio=area_ratio,
            blob2_dist=dist,
            blob2_cos2=cos2,
            blob2_sin2=sin2,
        )

        # Build padded ROI boxes from top blobs (plus remaining if any)
        raw_boxes: list[tuple[int, int, int, int]] = []
        for area, bx, by, bw, bh, _, _ in valid[:self.max_blobs]:
            pad = max(self.roi_min_pad, int(round(self.roi_pad_frac * max(bw, bh))))
            x0 = max(0, bx - pad)
            y0 = max(0, by - pad)
            x1 = min(w, bx + bw + pad)
            y1 = min(h, by + bh + pad)
            if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                raw_boxes.append((x0, y0, x1, y1))
        if len(valid) > self.max_blobs and raw_boxes:
            # Include remaining smaller blobs if they fall outside by taking union
            ux0 = min(b[1] for b in valid)
            uy0 = min(b[2] for b in valid)
            ux1 = max(b[1] + b[3] for b in valid)
            uy1 = max(b[2] + b[4] for b in valid)
            pad = self.roi_min_pad
            raw_boxes.append((max(0, ux0 - pad), max(0, uy0 - pad),
                              min(w, ux1 + pad), min(h, uy1 + pad)))

        boxes = _merge_overlapping_boxes(raw_boxes)
        box_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
        if box_area > 0.65 * frame_area:
            boxes = [(0, 0, w, h)]

        self.last_boxes = boxes
        self.hold_left = self.hold_frames
        return boxes, geom, mean_diff


# -----------------------------------------------------------------------------
# Per-frame aggregation
# -----------------------------------------------------------------------------

_EMPTY_FLOW_SCORES = dict(
    rot_orb=0.0, rot_omega=0.0, rot_sum=0.0, rot_abs=0.0,
    trans_x=0.0, trans_y=0.0, trans_mag=0.0,
    mean_mag=0.0, cancel_ratio=0.0,
    r_mean=0.0, r_cv=0.0, tan_frac=0.0,
    activity=0, cx=np.nan, cy=np.nan,
    dom_rot_omega=0.0, dom_activity=0, dom_cancel_ratio=0.0,
)


def _aggregate_active_vectors(xs: np.ndarray, ys: np.ndarray,
                              us: np.ndarray, vs: np.ndarray,
                              ms: np.ndarray,
                              rot_sum: float = 0.0,
                              rot_abs: float = 0.0,
                              r_reg: float = 5.0) -> dict:
    """Compute flow + physics features from active-pixel arrays in global coords."""
    n = int(len(ms))
    if n == 0:
        return dict(_EMPTY_FLOW_SCORES)

    w_sum = float(ms.sum())
    cx = float((xs * ms).sum() / w_sum)
    cy = float((ys * ms).sum() / w_sum)
    rx = xs - cx
    ry = ys - cy

    cross = rx * vs - ry * us
    r2 = rx * rx + ry * ry
    inertia = float(r2.sum())
    rot_orb = float(cross.sum())
    # Minimum effective lever arm prevents 1/r^2 spikes on tiny pixel clusters
    # while leaving sign(rot_omega) strictly unchanged.
    rot_omega = rot_orb / (inertia + float(n) * (r_reg * r_reg))

    tx = float(us.mean())
    ty = float(vs.mean())
    trans_mag = float(np.hypot(tx, ty))
    mean_mag = float(w_sum / n)
    cancel_ratio = float(trans_mag / (mean_mag + 1e-6))

    r = np.sqrt(r2)
    r_mean = float((r * ms).sum() / w_sum)
    r_var = float(((r - r_mean) ** 2 * ms).sum() / w_sum)
    r_cv = float(np.sqrt(max(0.0, r_var)) / (r_mean + 1e-6))

    v2_sum = float((us * us + vs * vs).sum())
    v_theta2_sum = float((cross * cross / (r2 + 1e-6)).sum())
    tan_frac = float(min(1.0, v_theta2_sum / (v2_sum + 1e-6)))

    return dict(
        rot_orb=rot_orb,
        rot_omega=rot_omega,
        rot_sum=rot_sum,
        rot_abs=rot_abs,
        trans_x=tx,
        trans_y=ty,
        trans_mag=trans_mag,
        mean_mag=mean_mag,
        cancel_ratio=cancel_ratio,
        r_mean=r_mean,
        r_cv=r_cv,
        tan_frac=tan_frac,
        activity=n,
        cx=cx,
        cy=cy,
        dom_rot_omega=rot_omega,
        dom_activity=n,
        dom_cancel_ratio=cancel_ratio,
    )


def frame_scores(flow: np.ndarray, mag_thr: float = 0.5,
                 offset_xy: tuple[int, int] = (0, 0),
                 compute_curl: bool = False,
                 r_reg: float = 5.0) -> dict:
    """Aggregate a single flow array -> scalars over |flow| > mag_thr."""
    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    active = mag > mag_thr
    if not np.any(active):
        return dict(_EMPTY_FLOW_SCORES)

    ys_i, xs_i = np.where(active)
    ox, oy = offset_xy
    xs = xs_i.astype(np.float64) + float(ox)
    ys = ys_i.astype(np.float64) + float(oy)
    us = u[active].astype(np.float64)
    vs = v[active].astype(np.float64)
    ms = mag[active].astype(np.float64)

    if compute_curl:
        curl = flow_curl(flow)
        c_act = curl[active]
        rot_sum = float(c_act.sum())
        rot_abs = float(np.abs(c_act).sum())
    else:
        rot_sum = 0.0
        rot_abs = 0.0

    return _aggregate_active_vectors(xs, ys, us, vs, ms,
                                     rot_sum=rot_sum, rot_abs=rot_abs,
                                     r_reg=r_reg)


def frame_scores_boxes(box_flows: list[tuple[int, int, np.ndarray]],
                       mag_thr: float = 0.5,
                       compute_curl: bool = False,
                       r_reg: float = 5.0) -> dict:
    """Aggregate active flow across one or more disjoint (x0, y0, flow) boxes."""
    if not box_flows:
        return dict(_EMPTY_FLOW_SCORES)
    if len(box_flows) == 1:
        x0, y0, fl = box_flows[0]
        return frame_scores(fl, mag_thr=mag_thr, offset_xy=(x0, y0),
                            compute_curl=compute_curl, r_reg=r_reg)

    xs_parts, ys_parts, us_parts, vs_parts, ms_parts = [], [], [], [], []
    dom_part = None
    dom_n = -1
    rot_sum = 0.0
    rot_abs = 0.0
    for x0, y0, fl in box_flows:
        u = fl[..., 0]
        v = fl[..., 1]
        mag = np.sqrt(u * u + v * v)
        active = mag > mag_thr
        n_box = int(active.sum())
        if n_box == 0:
            continue
        ys_i, xs_i = np.where(active)
        bx_arr = xs_i.astype(np.float64) + float(x0)
        by_arr = ys_i.astype(np.float64) + float(y0)
        bu_arr = u[active].astype(np.float64)
        bv_arr = v[active].astype(np.float64)
        bm_arr = mag[active].astype(np.float64)
        xs_parts.append(bx_arr)
        ys_parts.append(by_arr)
        us_parts.append(bu_arr)
        vs_parts.append(bv_arr)
        ms_parts.append(bm_arr)
        if n_box > dom_n:
            dom_n = n_box
            dom_part = (bx_arr, by_arr, bu_arr, bv_arr, bm_arr)
        if compute_curl:
            c_act = flow_curl(fl)[active]
            rot_sum += float(c_act.sum())
            rot_abs += float(np.abs(c_act).sum())

    if not ms_parts:
        return dict(_EMPTY_FLOW_SCORES)

    out = _aggregate_active_vectors(
        np.concatenate(xs_parts),
        np.concatenate(ys_parts),
        np.concatenate(us_parts),
        np.concatenate(vs_parts),
        np.concatenate(ms_parts),
        rot_sum=rot_sum,
        rot_abs=rot_abs,
        r_reg=r_reg,
    )
    if dom_part is not None and len(ms_parts) > 1:
        dom_sc = _aggregate_active_vectors(*dom_part, r_reg=r_reg)
        out['dom_rot_omega'] = dom_sc['rot_omega']
        out['dom_activity'] = dom_sc['activity']
        out['dom_cancel_ratio'] = dom_sc['cancel_ratio']
    return out


# -----------------------------------------------------------------------------
# Label-free per-video area calibration
# -----------------------------------------------------------------------------

def calibrate_flow_df(df: pd.DataFrame,
                      min_active_px: int = 25) -> tuple[pd.DataFrame, dict]:
    """Compute unsupervised tank-scale quantiles and add normalized area columns.

    Uses zero ground-truth labels:
      - `act_p50`: median `activity` across frames with `activity >= min_active_px`.
      - `fg_single_p50`: median `fg_area` across frames with `n_blobs == 1` and
        `fg_area >= min_active_px` (falls back to active `fg_area` median or `act_p50`).

    Adds `rel_activity` and `rel_fg_area` columns to `df` (in-place safe copy)
    and returns `(df, calibration_stats_dict)`.
    """
    df = df.copy()
    if len(df) == 0:
        df['rel_activity'] = pd.Series(dtype=float)
        df['rel_fg_area'] = pd.Series(dtype=float)
        return df, dict(act_p50=100.0, act_iqr=50.0, fg_single_p50=100.0,
                        n_active_frames=0)

    act_vals = df.loc[df['activity'] >= min_active_px, 'activity'].values
    if len(act_vals) >= 10:
        act_p25, act_p50, act_p75 = np.percentile(act_vals, [25, 50, 75])
        act_p50 = float(max(act_p50, float(min_active_px)))
        act_iqr = float(max(act_p75 - act_p25, 1.0))
    else:
        act_p50 = 150.0
        act_iqr = 75.0

    if 'fg_area' in df.columns and 'n_blobs' in df.columns:
        valid_fg = df[(df['n_blobs'] >= 1) & (df['fg_area'] >= min_active_px)]
        if len(valid_fg) >= 10:
            per_blob = (valid_fg['fg_area'].astype(np.float64) /
                        valid_fg['n_blobs'].clip(lower=1).astype(np.float64)).values
            fg_single_p50 = float(max(np.median(per_blob), float(min_active_px)))
        else:
            fg_single_p50 = act_p50
    else:
        fg_single_p50 = act_p50
        if 'fg_area' not in df.columns:
            df['fg_area'] = df['activity']

    df['rel_activity'] = df['activity'].astype(np.float64) / act_p50
    df['rel_fg_area'] = df['fg_area'].astype(np.float64) / fg_single_p50

    stats = dict(
        act_p50=act_p50,
        act_iqr=act_iqr,
        fg_single_p50=fg_single_p50,
        n_active_frames=int(len(act_vals)),
        n_total_frames=int(len(df)),
    )
    return df, stats


# -----------------------------------------------------------------------------
# Clip processing
# -----------------------------------------------------------------------------

def process_clip(clip_path: Path, out_parquet: Path,
                 downsample: float = 3.0,
                 crop_frac: float = 0.1,
                 mag_thr: float = 0.5,
                 blur_ksize: int = 3,
                 start_frame: int = 0,
                 end_frame: int | None = None,
                 frame_stride: int = 1,
                 motion_gate_thr: float = 0.0,
                 roi_mode: str = 'bbox',
                 mog2_lr: float = 5e-4,
                 roi_pad_frac: float = 0.20,
                 roi_min_pad: int = 28,
                 roi_hold_s: float = 1.0,
                 compute_curl: bool = False,
                 cv2_threads: int = 2,
                 save_calibration: bool = True,
                 progress_every: int = 0) -> pd.DataFrame:
    """Compute per-frame flow + foreground geometry features and save to parquet.

    `roi_mode`:
      - 'bbox': Adaptive MOG2 + frame-diff padded ROI boxes; Farneback runs only
        inside active ROI boxes and skips empty frames after `roi_hold_s`.
      - 'full': Dense Farneback over the entire cropped frame (MOG2 still logs
        foreground geometry columns for schema consistency).
    """
    if roi_mode not in ('bbox', 'full'):
        raise ValueError(f"roi_mode must be 'bbox' or 'full', got {roi_mode!r}")

    if cv2_threads is not None and cv2_threads >= 0:
        cv2.setNumThreads(int(cv2_threads))

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f'could not open {clip_path}')
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if end_frame is None or end_frame > n_total:
        end_frame = n_total
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst_w = int(round(src_w / downsample))
    dst_h = int(round(src_h / downsample))

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    t0 = time.time()
    stride = max(1, int(frame_stride))
    eff_fps = fps / stride
    hold_frames = max(1, int(round(roi_hold_s * eff_fps)))
    warmup_frames = max(10, int(round(1.0 * eff_fps)))

    # Scale spatial thresholds relative to reference downsample=2.0
    sp_scale = 2.0 / float(downsample)
    area_scale = sp_scale * sp_scale
    eff_mag_thr = float(mag_thr) * sp_scale
    eff_min_blob = max(6, int(round(25 * area_scale)))
    eff_min_cand = max(10, int(round(40 * area_scale)))
    eff_min_pad = max(16, int(round(roi_min_pad * sp_scale)))
    eff_pair_dist = 120.0 * sp_scale
    eff_r_reg = 5.0 * sp_scale
    eff_min_active_cal = max(8, int(round(25 * area_scale)))
    fb_params = farneback_params_for_downsample(downsample)

    tracker = MOG2RoiTracker(
        mog2_lr=mog2_lr,
        warmup_frames=warmup_frames,
        min_blob_area=eff_min_blob,
        roi_pad_frac=roi_pad_frac,
        roi_min_pad=eff_min_pad,
        pair_merge_dist=eff_pair_dist,
        min_cand_area=eff_min_cand,
        hold_frames=hold_frames,
    )

    rows: list[dict] = []
    prev = None
    n_gated = 0
    roi_px_sum = 0.0
    fi = start_frame
    read_counter = 0

    while fi < end_frame:
        if (read_counter % stride) != 0:
            ok = cap.grab()
            if not ok:
                break
            read_counter += 1
            fi += 1
            continue

        ok, frame = cap.read()
        if not ok:
            break
        read_counter += 1

        small = cv2.resize(frame, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        small = center_crop(small, crop_frac)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if blur_ksize and blur_ksize > 1:
            gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

        crop_h, crop_w = gray.shape[:2]
        crop_area = float(crop_h * crop_w)
        boxes, geom, mean_diff = tracker.update(gray, prev)

        if prev is not None:
            if motion_gate_thr > 0 and mean_diff < motion_gate_thr:
                s = dict(_EMPTY_FLOW_SCORES)
                roi_px_frac = 0.0
                n_gated += 1
            elif roi_mode == 'bbox':
                if not boxes:
                    s = dict(_EMPTY_FLOW_SCORES)
                    roi_px_frac = 0.0
                    n_gated += 1
                else:
                    box_flows = []
                    px_eval = 0
                    for x0, y0, x1, y1 in boxes:
                        fl = farneback_flow(prev[y0:y1, x0:x1], gray[y0:y1, x0:x1],
                                            **fb_params)
                        if stride > 1:
                            fl = fl / stride
                        box_flows.append((x0, y0, fl))
                        px_eval += (x1 - x0) * (y1 - y0)
                    s = frame_scores_boxes(box_flows, mag_thr=eff_mag_thr,
                                           compute_curl=compute_curl,
                                           r_reg=eff_r_reg)
                    roi_px_frac = float(px_eval / crop_area)
            else:
                fl = farneback_flow(prev, gray, **fb_params)
                if stride > 1:
                    fl = fl / stride
                s = frame_scores(fl, mag_thr=eff_mag_thr, offset_xy=(0, 0),
                                 compute_curl=compute_curl, r_reg=eff_r_reg)
                roi_px_frac = 1.0

            roi_px_sum += roi_px_frac
            s.update(geom)
            s['roi_px_frac'] = roi_px_frac
            s['frame'] = fi
            rows.append(s)

        prev = gray
        fi += 1
        step_every = max(1, progress_every // stride) if progress_every else 0
        if step_every and len(rows) > 0 and (len(rows) % step_every) == 0:
            elapsed = time.time() - t0
            done = fi - start_frame
            total = end_frame - start_frame
            rate = done / elapsed if elapsed else 0.0
            eta = (total - done) / rate if rate else 0.0
            n_rows = max(1, len(rows))
            gated_pct = 100.0 * n_gated / n_rows
            mean_roi_pct = 100.0 * roi_px_sum / n_rows
            print(f'  flow[{roi_mode},s={stride}]: {done}/{total} raw_fr '
                  f'({100*done/total:.1f}%)  {rate:.1f} raw_fps  '
                  f'roi={mean_roi_pct:.1f}%  skipped={gated_pct:.0f}%  '
                  f'eta {eta/60:.1f} min', flush=True)

    cap.release()

    df = pd.DataFrame(rows)
    df, cal_stats = calibrate_flow_df(df, min_active_px=eff_min_active_cal)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet)
    if save_calibration:
        cal_stats.update(dict(
            video=clip_path.name,
            start_frame=int(start_frame),
            end_frame=int(end_frame),
            frame_stride=int(stride),
            roi_mode=roi_mode,
            crop_frac=float(crop_frac),
            downsample=float(downsample),
            fb_params=fb_params,
            elapsed_sec=round(time.time() - t0, 2),
        ))
        cal_path = out_parquet.with_suffix('.calibration.json')
        cal_path.write_text(json.dumps(cal_stats, indent=2) + '\n')
    return df
