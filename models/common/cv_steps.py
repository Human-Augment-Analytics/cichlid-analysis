"""Computer-vision step features from the raw video: optical flow and DINOv2, one row per 15-frame step.

    python -m models.common.cv_steps --mp4 data/0031_vid.mp4 --pose data/0031_vid.parquet \\
        --pairs data/0031_vid_pairs.parquet --out data/0031_vid_cvsteps.npz [--no-dino] [--device cuda]

``--mp4`` can also be an http(s) URL (for example a Dropbox link ending dl=1): ffmpeg decodes the stream, so the
video does not have to be stored.

The RL agents read the file as extra step-observation columns (feature sets ending in 'flow' or
'flowdino', models/rl_fqi/features.py). Every value is in body-length or angle units, so the
camera zoom of a video does not change it.

Terms
-----
BL
    The video's median ``body_length_px`` (pose table), in source pixels.
pair crop
    A square of 3 BL centred on the midpoint of the closest fish pair (smallest
    ``centroid_distance_px`` in the pair table) at the step's middle frame. The same crop is used
    for all frames of the step. Steps without a tracked pair have no crop (NaN features,
    ``flow_present`` 0).
flow pair
    Two consecutive frames ``(t, t + 1)``, ``t`` = 0, 3, 6, 9, 12 frames into the step: 5 per step.
    Dense Farneback flow (Farneback, 2003; the parameters of models/optical-flow/flow.py).
active pixel
    A pixel whose flow is faster than ``ACTIVE_BL`` body lengths per frame.

Columns (means over the step's 5 flow pairs)
--------------------------------------------
flow_omega_mid     angular velocity of the active pixels about the crop centre (the pair midpoint),
                   sum(r x v) / sum(|r|^2), rad/frame; + = clockwise on screen
flow_omega_act     the same about the flow-weighted centroid of the active pixels (models/optical-flow)
flow_sign_mid, flow_sign_act
                   mean sign of the two angular velocities (-1..1): rotation consistency, whatever its speed
flow_abs_sign_mid  |flow_sign_mid|: consistent rotation in either direction
flow_speed         mean flow speed of the active pixels, BL/frame
flow_trans         speed of the mean flow vector (translation of the active region), BL/frame
flow_active        share of the crop's pixels that are active
flow_present       share of the step's flow pairs that had a crop
frame_omega, frame_sign, frame_active
                   tracker-free: the same on the whole frame at a quarter of the resolution
dino_000..dino_383 DINOv2 ViT-S/14 CLS embedding of the pair crop at the step's middle frame, rotated so
                   the line between the fish is horizontal, 224 px (float16; NaN without a crop)
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import polars as pl

STEP = 15  # frames; models/rl_fqi/mdp.STEP (not imported: this script also runs without the RL code's deps)
CROP_BL = 3.0
FLOW_SIZE = 96  # crop pixels: 1 px = CROP_BL / FLOW_SIZE BL
DINO_SIZE = 224
ACTIVE_BL = 0.01  # BL per frame (0.3 BL/s at 30 fps)
FLOW_OFFSETS = (0, 3, 6, 9, 12)
MIDDLE = STEP // 2
FLOW_COLUMNS = ['flow_omega_mid', 'flow_omega_act', 'flow_sign_mid', 'flow_sign_act', 'flow_abs_sign_mid',
                'flow_speed', 'flow_trans', 'flow_active', 'flow_present', 'frame_omega', 'frame_sign',
                'frame_active']
DINO_COLUMNS = [f'dino_{i:03d}' for i in range(384)]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def farneback(prev, cur):
    return cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def rotation(flow, threshold, centre=None):
    """(omega about centre or the active centroid, speed, translation speed, active share) of a flow field."""
    u, v = flow[..., 0], flow[..., 1]
    mag = np.hypot(u, v)
    active = mag > threshold
    n = int(active.sum())
    if n < 4:
        return 0.0, 0.0, 0.0, 0.0, n / mag.size
    ys, xs = np.nonzero(active)
    us, vs, ms = u[active], v[active], mag[active]
    out = []
    for c in (centre, None):
        if c is None:
            cx, cy = (xs * ms).sum() / ms.sum(), (ys * ms).sum() / ms.sum()
        else:
            cx, cy = c
        rx, ry = xs - cx, ys - cy
        out.append(float((rx * vs - ry * us).sum() / ((rx * rx + ry * ry).sum() + 1e-6)))
    return out[0], out[1], float(ms.mean()), float(np.hypot(us.mean(), vs.mean())), n / mag.size


def crop_matrix(centre, side, size, angle=0.0):
    """Inverse affine map (crop pixels -> video pixels) of a square crop, rotated by ``angle`` rad."""
    k = side / size
    c, s = np.cos(angle), np.sin(angle)
    right, down = np.array([c, s]) * k, np.array([-s, c]) * k
    origin = np.asarray(centre) - size / 2 * (right + down)
    return np.array([[right[0], down[0], origin[0]], [right[1], down[1], origin[1]]], np.float32)


def crop(frame, centre, side, size, angle=0.0):
    """Square crop of ``side`` video pixels around ``centre``, rotated by ``angle``, as ``size`` x ``size``.

    The frame is first shrunk (INTER_AREA) to about twice the crop resolution, so the bilinear warp
    does not alias.
    """
    scale = min(1.0, 2 * size / side)
    if scale < 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    matrix = crop_matrix(np.asarray(centre) * scale, side * scale, size, angle)
    return cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def pair_geometry(pose_path, pairs_path, steps):
    """Per step: (midpoint x, y, pair angle) of the closest pair at the middle frame (or nearest frame of the step)."""
    pose = pl.scan_parquet(pose_path).select('FrameNum', 'TrackID', 'X_center', 'Y_center', 'body_length_px')
    bl = float(pose.select(pl.col('body_length_px').median()).collect().item())
    pairs = (pl.scan_parquet(pairs_path).select('FrameNum', 'TrackID_1', 'TrackID_2', 'centroid_distance_px')
             .drop_nulls().sort('centroid_distance_px').group_by('FrameNum').first())
    xy = pose.select('FrameNum', 'TrackID', 'X_center', 'Y_center')
    table = (pairs.join(xy.rename({'TrackID': 'TrackID_1', 'X_center': 'x1', 'Y_center': 'y1'}),
                        on=['FrameNum', 'TrackID_1'])
             .join(xy.rename({'TrackID': 'TrackID_2', 'X_center': 'x2', 'Y_center': 'y2'}), on=['FrameNum', 'TrackID_2'])
             .with_columns(step=pl.col('FrameNum') // STEP, gap=(pl.col('FrameNum') % STEP - MIDDLE).abs())
             .sort('gap').group_by('step').first().collect())
    geometry = np.full((steps, 3), np.nan)
    keep = table.filter(pl.col('step') < steps)
    s = keep['step'].to_numpy()
    x1, y1, x2, y2 = (keep[c].to_numpy() for c in ('x1', 'y1', 'x2', 'y2'))
    geometry[s] = np.column_stack([(x1 + x2) / 2, (y1 + y2) / 2, np.arctan2(y2 - y1, x2 - x1)])
    return geometry, bl


def frames(path, total, reconnects=20):
    """(index, BGR frame) of frames 0 .. total - 1, decoded in a background thread.

    A stream that ends early (a dropped connection) is opened again and continues at the next frame;
    OpenCV's ffmpeg seek is frame-exact (checked against a sequential read).
    """
    out = queue.Queue(maxsize=64)

    def read():
        index, failures = 0, 0
        while index < total and failures <= reconnects:
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            if index and capture.isOpened():
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                if int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                    capture.release()
                    failures += 1
                    time.sleep(10)
                    continue
            while index < total:
                ok, frame = capture.read()
                if not ok:
                    break
                out.put((index, frame))
                index += 1
                failures = 0
            capture.release()
            if index < total:
                failures += 1
                print(f'  stream ended at frame {index:,}; reconnecting ({failures}/{reconnects})', flush=True)
                time.sleep(10)
        out.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (item := out.get()) is not None:
        yield item


def dino_encoder(device):
    import torch

    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').eval().to(device)

    def encode(batch):
        x = (np.stack(batch).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.no_grad():
            return model(torch.from_numpy(x).permute(0, 3, 1, 2).to(device)).float().cpu().numpy()

    return encode


def extract(mp4, pose, pairs, out, dino=True, device='cpu', frame_count=None, batch=128):
    capture = cv2.VideoCapture(str(mp4), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise SystemExit(f'cannot open {mp4}')
    total = frame_count or int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    steps = -(-total // STEP)
    geometry, bl = pair_geometry(pose, pairs, steps)
    side = CROP_BL * bl
    threshold_crop = ACTIVE_BL * FLOW_SIZE / CROP_BL  # crop pixels per frame
    quarter = (width // 4, height // 4)
    threshold_frame = ACTIVE_BL * bl / 4
    per_pair = np.full((steps, len(FLOW_OFFSETS), 8), np.nan, np.float32)
    encode = dino_encoder(device) if dino else None
    embeddings = np.full((steps, len(DINO_COLUMNS)), np.nan, np.float16) if dino else None
    pending, pending_steps = [], []
    previous = None
    started = time.time()
    decoded = 0
    for index, frame in frames(mp4, total):
        decoded = index + 1
        step, offset = divmod(index, STEP)
        g = geometry[step]
        has_crop = np.isfinite(g).all()
        flow_slot = offset in FLOW_OFFSETS or offset - 1 in FLOW_OFFSETS
        if flow_slot:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, quarter, interpolation=cv2.INTER_AREA)
            patch = crop(gray, g[:2], side, FLOW_SIZE) if has_crop else None
            if offset - 1 in FLOW_OFFSETS and previous is not None:
                slot = FLOW_OFFSETS.index(offset - 1)
                f_omega, _, _, _, f_active = rotation(farneback(previous[0], small), threshold_frame)
                row = per_pair[step, slot]
                row[5], row[6], row[7] = f_omega, np.sign(f_omega), f_active
                if patch is not None and previous[1] is not None:
                    centre = (FLOW_SIZE / 2 - 0.5, FLOW_SIZE / 2 - 0.5)
                    o_mid, o_act, speed, trans, active = rotation(farneback(previous[1], patch), threshold_crop, centre)
                    scale = CROP_BL / FLOW_SIZE  # crop px -> BL
                    row[:5] = o_mid, o_act, speed * scale, trans * scale, active
            previous = (small, patch) if offset in FLOW_OFFSETS else None
        if dino and offset == MIDDLE and has_crop:
            rgb = cv2.cvtColor(crop(frame, g[:2], side, DINO_SIZE, g[2]), cv2.COLOR_BGR2RGB)
            pending.append(rgb)
            pending_steps.append(step)
            if len(pending) == batch:
                embeddings[pending_steps] = encode(pending)
                pending, pending_steps = [], []
        if index % (STEP * 20_000) == 0 and index:
            rate = index / (time.time() - started)
            print(f'  frame {index:,}/{total:,} ({rate:.0f} fps, {(total - index) / rate / 60:.0f} min left)', flush=True)
    if decoded < total:  # a dropped stream or a short file: do not write steps that were never seen
        raise SystemExit(f'{mp4}: decoded {decoded:,} of {total:,} frames')
    if dino and pending:
        embeddings[pending_steps] = encode(pending)
    o_mid, o_act, speed, trans, active = (per_pair[..., k] for k in range(5))
    present = np.isfinite(o_mid)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN steps (no crop) stay NaN
        sign_mid = np.nanmean(np.sign(o_mid), 1)
        columns = [np.nanmean(o_mid, 1), np.nanmean(o_act, 1), sign_mid, np.nanmean(np.sign(o_act), 1),
                   np.abs(sign_mid), np.nanmean(speed, 1), np.nanmean(trans, 1), np.nanmean(active, 1),
                   present.mean(1), np.nanmean(per_pair[..., 5], 1), np.nanmean(per_pair[..., 6], 1),
                   np.nanmean(per_pair[..., 7], 1)]
    flow = np.column_stack(columns).astype(np.float32)
    info = {'frames': total, 'step': STEP, 'body_length_px': bl, 'crop_bl': CROP_BL, 'active_bl': ACTIVE_BL,
            'width': width, 'height': height, 'steps_with_crop': int(np.isfinite(geometry).all(1).sum()),
            'seconds': round(time.time() - started, 1), 'mp4': str(mp4).split('?')[0]}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + '.part.npz')
    arrays = {'flow': flow, 'flow_columns': np.asarray(FLOW_COLUMNS), 'info': np.asarray(json.dumps(info))}
    if dino:
        arrays.update(dino=embeddings, dino_columns=np.asarray(DINO_COLUMNS))
    np.savez(partial, **arrays)
    partial.replace(out)
    print(f'Wrote {out}: {steps:,} steps, {info["steps_with_crop"]:,} with a pair crop, {info["seconds"]:.0f} s',
          flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mp4', required=True, help='video file or http(s) URL')
    parser.add_argument('--pose', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=None, help='frame count (default: the video container\'s)')
    parser.add_argument('--no-dino', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=None)
    args = parser.parse_args()
    if args.threads:
        cv2.setNumThreads(args.threads)
        if not args.no_dino:
            import torch
            torch.set_num_threads(args.threads)
    extract(args.mp4, args.pose, args.pairs, args.out, not args.no_dino, args.device, args.frames)


if __name__ == '__main__':
    main()
