"""Batch Optical-Flow + MOG2 feature extractor with experiment consistency checks.

Extracts full-video per-frame features into `outputs/optical-flow/features/`
using the locked canonical configuration:
  downsample=3.0, crop_frac=0.1, mag_thr=0.5, blur_ksize=3,
  roi_mode='bbox', frame_stride=1, fb_params=(levels=2, winsize=11, poly_sigma=1.1).

Uses atomic `.tmp.parquet` writes so interrupted runs never leave partial caches,
caps parallelism strictly at <= 2 CPU workers, and verifies config consistency
across all completed feature files via `flow.assert_consistent_extractions`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import flow  # noqa: E402


CANONICAL_CFG = dict(
    downsample=3.0,
    crop_frac=0.1,
    mag_thr=0.5,
    blur_ksize=3,
    frame_stride=1,
    motion_gate_thr=0.0,
    roi_mode='bbox',
    cv2_threads=2,
)


def _extract_one(job: dict) -> dict:
    video_path = Path(job['video_path'])
    out_parquet = Path(job['out_parquet'])
    cal_path = out_parquet.with_suffix('.calibration.json')
    skip_existing = bool(job['skip_existing'])
    progress_every = int(job['progress_every'])

    if skip_existing and out_parquet.exists() and cal_path.exists():
        cal = json.loads(cal_path.read_text())
        print(f"[skip] {video_path.stem}: cached ({cal.get('n_total_frames')} rows, "
              f"{cal.get('elapsed_sec')}s)", flush=True)
        return dict(stem=video_path.stem, out_parquet=str(out_parquet), cal=cal)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_parquet.with_name(out_parquet.stem + '.tmp.parquet')
    if tmp_parquet.exists():
        tmp_parquet.unlink()

    print(f"[start] {video_path.stem} -> {out_parquet}", flush=True)
    t0 = time.time()
    flow.process_clip(
        video_path,
        tmp_parquet,
        save_calibration=True,
        progress_every=progress_every,
        **CANONICAL_CFG,
    )
    elapsed = time.time() - t0

    tmp_cal = tmp_parquet.with_suffix('.calibration.json')
    cal = json.loads(tmp_cal.read_text())
    cal['elapsed_sec'] = round(elapsed, 2)

    tmp_parquet.replace(out_parquet)
    cal_path.write_text(json.dumps(cal, indent=2) + '\n')
    if tmp_cal.exists():
        tmp_cal.unlink()

    n_rows = int(cal.get('n_total_frames', 0))
    fps = (n_rows + 1) / max(elapsed, 1e-6)
    print(f"[done]  {video_path.stem}: {n_rows} rows in {elapsed/60:.1f} min "
          f"({fps:.1f} raw_fps)", flush=True)
    return dict(stem=video_path.stem, out_parquet=str(out_parquet), cal=cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos-dir', type=Path,
                    default=REPO_ROOT / 'ground_truth_annotations/data')
    ap.add_argument('--out-dir', type=Path,
                    default=REPO_ROOT / 'outputs/optical-flow/features')
    ap.add_argument('--videos', nargs='*', default=None,
                    help='Optional video stems to process (e.g. 0007_vid_day05 0031_vid). '
                         'Defaults to all *.mp4 in --videos-dir.')
    ap.add_argument('--workers', type=int, default=2,
                    help='Parallel CPU workers (strictly capped at 2).')
    ap.add_argument('--progress-every', type=int, default=54000,
                    help='Print progress every N frames (~5%% of a 10-h video).')
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    workers = min(2, max(1, int(args.workers)))
    all_mp4s = {p.stem: p for p in sorted(args.videos_dir.glob('*.mp4'))}
    if args.videos:
        selected = []
        for v in args.videos:
            stem = v[:-4] if v.endswith('.mp4') else v
            if stem not in all_mp4s:
                raise SystemExit(f'Video {stem!r} not found in {sorted(all_mp4s)}')
            selected.append(all_mp4s[stem])
    else:
        selected = list(all_mp4s.values())

    jobs = [
        dict(
            video_path=str(mp4),
            out_parquet=str(args.out_dir / f'{mp4.stem}.parquet'),
            skip_existing=args.skip_existing,
            progress_every=args.progress_every,
        )
        for mp4 in selected
    ]

    print(f'Extracting {len(jobs)} video(s) with workers={workers}, '
          f'canonical_cfg={CANONICAL_CFG}', flush=True)
    t_all = time.time()
    if workers == 1 or len(jobs) == 1:
        for j in jobs:
            _extract_one(j)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_one, j) for j in jobs]
            for fut in as_completed(futs):
                fut.result()

    # Enforce consistency across all extracted parquets in out-dir
    existing_parquets = sorted(
        p for p in args.out_dir.glob('*.parquet') if not p.name.endswith('.tmp.parquet')
    )
    sig = flow.assert_consistent_extractions(existing_parquets)
    dt_min = (time.time() - t_all) / 60.0
    print(f'\nAll {len(jobs)} job(s) finished in {dt_min:.1f} min. '
          f'Verified consistent signature across {len(existing_parquets)} file(s): {sig}',
          flush=True)


if __name__ == '__main__':
    main()
