"""Dense optical-flow features for circling detection (Method A).

Runs Farneback dense optical flow on the center-cropped, downsampled frame and
aggregates motion scores inside the flow-magnitude activity mask
(`|flow| > mag_thr`).

Per-frame features saved per clip:
    rot_orb   : sum of (r x v) over active pixels, about the activity centroid
                > 0 => CW on screen, < 0 => CCW.    Primary rotation signal.
    rot_omega : best-fit mean angular velocity = rot_orb / sum(r^2).  Normalised.
    rot_sum   : signed sum of pixel-wise curl inside the activity mask.
                Kept for comparison -- near-zero inside rigid translating bodies,
                so it misses the pair rotation (curl lives in the gap between
                the fish, where there is no motion so no active pixels).
    trans_mag : |mean flow vector| inside activity mask          (translation)
    trans_x, trans_y : components of the mean flow vector
    mean_mag  : mean |flow| inside activity mask                 (bulk motion)
    activity  : number of active pixels
    cx, cy    : activity centroid (downsampled-image coords)

Sign convention: image coords have y pointing DOWN, so for r = (rx, ry) and
v = (u, v), the quantity (rx*v - ry*u) is positive for CW-on-screen rotation.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Small spatial-crop utility used by every stage.
# -----------------------------------------------------------------------------

def center_crop(img: np.ndarray, crop_frac: float) -> np.ndarray:
    """Crop `crop_frac` fraction off each side. crop_frac=0.1 keeps centre 80%.

    Used to exclude tank-wall fixtures / reflections at the frame boundary,
    which otherwise dominate the foreground mask.
    """
    if crop_frac <= 0:
        return img
    H, W = img.shape[:2]
    dw = int(W * crop_frac)
    dh = int(H * crop_frac)
    return img[dh:H - dh, dw:W - dw]


# -----------------------------------------------------------------------------
# Flow + derived fields
# -----------------------------------------------------------------------------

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
    raw = dv_dx - du_dy        # positive = CCW in a y-up frame
    return -raw                # flip => positive = CW on screen


# -----------------------------------------------------------------------------
# Per-frame aggregation
# -----------------------------------------------------------------------------

_EMPTY_SCORES = dict(
    rot_orb=0.0, rot_omega=0.0, rot_sum=0.0, rot_abs=0.0,
    trans_x=0.0, trans_y=0.0, trans_mag=0.0,
    mean_mag=0.0, activity=0, cx=np.nan, cy=np.nan,
)


def frame_scores(flow: np.ndarray, mag_thr: float = 0.5) -> dict:
    """Aggregate flow -> scalars over the activity mask (|flow| > mag_thr).

    Primary rotation signal is orbital angular momentum about the (flow-mag
    weighted) centroid of the activity region:  sum_i (rx_i * v_i - ry_i * u_i).
    This is non-zero for a pair rotating around a shared center even when the
    two bodies are individually translating, which is the case for circling.
    """
    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    active = mag > mag_thr
    n = int(active.sum())
    if n == 0:
        return dict(_EMPTY_SCORES)

    ys, xs = np.where(active)
    us = u[active]
    vs = v[active]
    ms = mag[active]

    # Flow-magnitude-weighted activity centroid
    w_sum = ms.sum()
    cx = float((xs * ms).sum() / w_sum)
    cy = float((ys * ms).sum() / w_sum)
    rx = xs - cx
    ry = ys - cy

    cross = rx * vs - ry * us          # z-component of r x v (CW on screen = +)
    inertia = float((rx * rx + ry * ry).sum())
    rot_orb = float(cross.sum())
    rot_omega = rot_orb / (inertia + 1e-6)

    # Keep pixel-wise curl for diagnostic comparison
    curl = flow_curl(flow)
    rot_sum = float(curl[active].sum())
    rot_abs = float(np.abs(curl[active]).sum())

    return dict(
        rot_orb=rot_orb,
        rot_omega=rot_omega,
        rot_sum=rot_sum,
        rot_abs=rot_abs,
        trans_x=float(us.mean()),
        trans_y=float(vs.mean()),
        trans_mag=float(np.hypot(us.mean(), vs.mean())),
        mean_mag=float(ms.mean()),
        activity=n,
        cx=cx, cy=cy,
    )


# -----------------------------------------------------------------------------
# Clip processing
# -----------------------------------------------------------------------------

def process_clip(clip_path: Path, out_parquet: Path,
                 downsample: float = 2.0,
                 crop_frac: float = 0.1,
                 mag_thr: float = 0.5,
                 blur_ksize: int = 3,
                 start_frame: int = 0,
                 end_frame: int | None = None,
                 frame_stride: int = 1,
                 motion_gate_thr: float = 0.0,
                 progress_every: int = 0) -> pd.DataFrame:
    """Compute per-frame flow features and save to parquet.

    By default processes the entire clip. Pass `start_frame`/`end_frame` to
    process a subrange of the source video (useful for running on the full
    10 h source mp4 without extracting an intermediate clip).

    All spatial coordinates in the returned DF are in the (downsampled, centre-
    cropped) coord system.

    `blur_ksize` applies a small Gaussian blur before computing flow to
    suppress single-pixel sand-speckle noise. 0 or 1 disables.

    `frame_stride > 1` samples every Nth frame to speed processing. The flow
    between sampled frames represents `stride` frames of real motion, so we
    rescale it by 1/stride to keep magnitudes consistent with stride=1. Frame
    indices stored in the parquet are the ORIGINAL source frame indices.

    `motion_gate_thr > 0` skips Farneback on frame pairs whose mean absolute
    frame-difference is below this threshold (in grayscale units per pixel).
    Produces zero flow features for those samples -- useful for quiet
    stretches (fish sleeping, lights off).

    `progress_every` > 0 prints a progress line every N processed frames.
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f'could not open {clip_path}')
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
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

    rows: list[dict] = []
    prev = None
    n_gated = 0
    fi = start_frame
    read_counter = 0
    while fi < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (read_counter % stride) != 0:
            # Skip this raw frame -- we only sample every `stride`-th one.
            read_counter += 1
            fi += 1
            continue
        read_counter += 1

        small = cv2.resize(frame, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        small = center_crop(small, crop_frac)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if blur_ksize and blur_ksize > 1:
            gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

        if prev is not None:
            # Motion gate: check whether anything moved
            if motion_gate_thr > 0:
                diff = float(np.mean(np.abs(gray.astype(np.int16) -
                                             prev.astype(np.int16))))
            else:
                diff = None
            if diff is not None and diff < motion_gate_thr:
                s = dict(_EMPTY_SCORES)
                n_gated += 1
            else:
                flow = farneback_flow(prev, gray)
                if stride > 1:
                    flow = flow / stride
                s = frame_scores(flow, mag_thr=mag_thr)
            s['frame'] = fi
            rows.append(s)
        prev = gray
        fi += 1
        if progress_every and (fi - start_frame) % progress_every == 0:
            elapsed = time.time() - t0
            done = fi - start_frame
            total = end_frame - start_frame
            rate = done / elapsed if elapsed else 0
            eta = (total - done) / rate if rate else 0
            gated_pct = 100 * n_gated / max(1, len(rows))
            print(f'  flow: {done}/{total} frames  '
                  f'({100*done/total:.1f}%)  {rate:.1f} fps  '
                  f'gated={gated_pct:.0f}%  eta {eta/60:.1f} min', flush=True)
    cap.release()

    df = pd.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet)
    return df
