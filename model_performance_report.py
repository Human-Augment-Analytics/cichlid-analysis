# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "imageio-ffmpeg==0.6.0",
#     "marimo==0.24.0",
#     "matplotlib==3.11.2",
#     "opencv-python-headless==5.0.0.93",
#     "polars==1.44.1",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    from colorsys import hsv_to_rgb
    from io import BytesIO
    from math import isfinite
    from pathlib import Path

    import cv2
    import imageio_ffmpeg
    import marimo as mo
    import polars as pl
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import StrMethodFormatter

    from evaluation.evaluate import (ANNOTATION_DIR, evaluate, read_ground_truth, read_ground_truth_labels,
                                     read_intervals, summary_view)
    from evaluation.evaluate_models import window_report
    from evaluation.generalizability import MODAL_HOLDOUT_BATCHES, SEED, holdout_prediction_files, split_videos
    from evaluation.metrics import LABEL_TAU
    from models.logistic_regression.features import KEYPOINTS
    from models.logistic_regression.train import VIDEO_FRAMES
    from video_source import TABLE_URLS, VIDEO_URLS, VideoReader, download

    ROOT = Path(__file__).resolve().parent
    # data/ next to this notebook, else ../data; downloads go to ./data if neither exists
    DATA_DIR = next((d for d in (ROOT / "data", ROOT.parent / "data") if d.is_dir()), ROOT / "data")
    CLIPS_DIR = ROOT / "outputs" / "clips"
    FPS = 30


@app.cell(hide_code=True)
def _():
    holdout, cv_videos = split_videos()
    mo.md(f"""
    # Model performance report

    Final holdout performance on **`{holdout}`**. `random.Random({SEED}).choice(...)` over the sorted
    annotated videos picks this video, so it is fixed by the seed. No cross-validation fold trains or
    tests on it. Each trainable model trained on the other {len(cv_videos)} annotated videos and then
    predicted the whole holdout video once.

    Predicted spans come from these files:

    | Source | Prediction file |
    |-|-|
    | Modal | `outputs/generalizability/modal/<batch>/holdout/<run>/{holdout}/predictions/<model>/{holdout}.csv`, batches {", ".join(f"`{_b}`" for _b in MODAL_HOLDOUT_BATCHES)} |
    | local | `outputs/generalizability/holdout/final/{holdout}/predictions/<model>/{holdout}.csv` |
    | rule-based | `outputs/generalizability/rule_based/predictions/{holdout}.csv` (no training step) |

    A run is used only when its `fold.json` gives `{holdout}` as the test video and all
    {len(cv_videos)} other videos as the training videos. If more than one run has the same model and
    reviewed-negatives setting, the first source in the table is used. If a model ran both with and without
    reviewed hard negatives, the name of the run without them ends in `_without_negatives`.

    | Source | Command |
    |-|-|
    | Modal | `modal run modal_runs/generalizability.py` (see its options for the holdout phase) |
    | local | `uv run python -m evaluation.generalizability --final` |
    | rule-based | `uv run python -m models.rule_based.predict --videos {holdout} --output-dir outputs/generalizability/rule_based/predictions` |

    Ground truth comes from finalized `circling_annotations_vid*.csv` files.
    """)
    return (holdout,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Metrics
    ### Mean over Frames (MoF)

    $$MoF = \frac{\text{\# of correct frames}}{\text{\# of all frames}}$$

    ### Edit Score
    Based on the Levenshtein or edit distance and tallies the minimum number of
    insertions, deletions, and replacement operations required
    to convert one segment sequence into another.

    $$\text{Edit Score} = \big ( 1 - \frac{e[|X|, |Y |]}{ max(|X|, |Y |) } \big ) \cdot 100 $$

    ### Frame IoU
    With $A$ the frames a model predicts as circling in a video and $B$ the frames annotated
    as circling:

    $$\text{IoU} = \frac{|A \cap B|}{|A \cup B|}$$

    ### Circling direction
    For models whose predictions have a `Direction` column (`CW` / `CCW`). Predicted
    and ground-truth segments are paired as in F1@10. For each direction $d$, a
    predicted $d$ segment paired with a ground-truth $d$ segment is a true positive;
    any other predicted $d$ segment is a false positive, and ground-truth $d$ segments
    without a true positive are false negatives:

    $$P_d = \frac{TP_d}{TP_d + FP_d} \qquad R_d = \frac{TP_d}{TP_d + FN_d} \qquad
      F1_d = \frac{2 P_d R_d}{P_d + R_d}$$

    Direction F1 is the mean of $F1_{CW}$ and $F1_{CCW}$, so it also penalises missed and
    spurious events. Direction accuracy is the fraction of paired segments with the
    correct direction, so it judges direction alone.

    ### Number of cycles
    For models whose predictions have a `Cycles` column. With $e_i$ = predicted −
    annotated circles for each of the $n$ paired segments:

    $$\text{MAE} = \frac{1}{n}\sum |e_i| \qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum e_i^2}
      \qquad \text{bias} = \frac{1}{n}\sum e_i$$

    Positive bias means over-counting. Total annotated and predicted cycles per video are
    in the per-video table (`gt_cycles`, `pred_cycles`).

    Ground-truth direction and circles come from `circling_annotations_vid*.csv`: each
    merged span takes the direction covering most of its frames and the circles of the
    annotated events it overlaps, prorated by overlap. Spans with no annotated event
    are left out of these metrics.
    """)
    return


@app.cell(hide_code=True)
def _(holdout):
    models = holdout_prediction_files()
    mo.stop(not models, mo.md(f"No final holdout predictions found for `{holdout}`."))
    gt = read_ground_truth().filter(pl.col("video_id") == holdout)
    _gt_labels = read_ground_truth_labels().filter(pl.col("video_id") == holdout)
    _num_frames = {holdout: VIDEO_FRAMES[holdout]} if holdout in VIDEO_FRAMES else None
    _predictions = {_name: read_intervals(_path, labels=True, scores=True).filter(pl.col("video_id") == holdout)
                    for _name, (_path, _, _) in models.items()}
    _evaluations = {
        _name: evaluate(gt, _predicted, num_frames=_num_frames, gt_labels=_gt_labels, videos=[holdout])
        for _name, _predicted in _predictions.items()
    }
    # Best F1@50 first, so the clip preview opens on the strongest model.
    _order = sorted(_evaluations, key=lambda _name: -(_evaluations[_name][0].row(-1, named=True)["f1@50"] or 0))
    models = {_name: models[_name] for _name in _order}
    predictions = {_name: _predictions[_name] for _name in _order}
    evaluations = {_name: _evaluations[_name] for _name in _order}
    return evaluations, gt, models, predictions


@app.cell(hide_code=True)
def _(evaluations, holdout, models, predictions):
    _comparison = pl.DataFrame([
        {"model": _name, "source": models[_name][1], "reviewed_negatives": models[_name][2],
         "predicted_spans": predictions[_name].height,
         **{_key: _overall.get(_key) for _key in (
             "mof", "edit_score", "f1@10", "f1@25", "f1@50", "map@10", "map@30",
             "map@50", "map@70", "map_avg", "frame_precision", "frame_recall",
             "frame_f1", "frame_iou", "direction_f1", "cw_f1", "ccw_f1",
             "direction_accuracy", "cycle_mae", "cycle_rmse", "cycle_bias",
             "strict_attribute_direction_accuracy",
             "strict_attribute_direction_balanced_accuracy",
             "strict_attribute_cycle_mae", "strict_attribute_cycle_wape",
             "strict_attribute_cycle_within_1")}}
        for _name, (_results, _) in evaluations.items()
        for _overall in [_results.row(-1, named=True)]
    ])
    mo.vstack([
        mo.md(f"## Model comparison\n\nFinal holdout metrics on `{holdout}` · ground truth "
              f"`{ANNOTATION_DIR.relative_to(ROOT)}/circling_annotations_vid*.csv`. "
              "Direction and cycle metrics pair segments at "
              f"IoU ≥ {LABEL_TAU / 100}; strict attribute columns use IoU ≥ 0.5. "
              "mAP is shown only when predictions contain a finite Score."),
        mo.ui.table(_comparison, selection=None, pagination=False),
        mo.ui.tabs({_name: summary_view(_results, _warnings)
                    for _name, (_results, _warnings) in evaluations.items()}),
    ])
    return


@app.cell(hide_code=True)
def _(evaluations, gt, predictions):
    _windows = window_report(gt, evaluations, predictions)
    mo.vstack([
        mo.md("""
        ## 60 s windows (SARTAB resolution)

        Windows of 60 s every 30 s. A window is circling when it overlaps a span; balanced
        accuracy and F1 compare ground-truth and predicted windows.
        """),
        mo.ui.table(_windows, selection=None, pagination=False) if _windows.height else mo.md(""),
    ])
    return


@app.function(hide_code=True)
def track_color(track_id):
    """Return a stable, distinct BGR color for a TrackID."""
    rgb = hsv_to_rgb((int(track_id) * 0.61803398875) % 1, 0.75, 1.0)
    return tuple(round(channel * 255) for channel in reversed(rgb))


@app.function(hide_code=True)
def overlay_poses(frame, frame_poses, scale=1.0):
    """Draw every track's keypoints, colored by TrackID, on a BGR frame in place."""
    height, width = frame.shape[:2]
    for row in frame_poses.iter_rows(named=True):
        color = track_color(row["TrackID"])
        for name in KEYPOINTS:
            x, y = row[f"{name}_x"], row[f"{name}_y"]
            if x is None or y is None or not isfinite(x) or not isfinite(y):
                continue
            point = round(x * scale), round(y * scale)
            if 0 <= point[0] < width and 0 <= point[1] < height:
                cv2.circle(frame, point, 4, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)
    return frame


@app.function(hide_code=True)
def overlay_legend(frame, track_ids, labels):
    """Top-left status badges and a top-right TrackID legend, drawn in place."""
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.5
    for index, (text, color) in enumerate(labels):
        text_width = cv2.getTextSize(text, font, scale, 1)[0][0]
        top = 8 + index * 24
        cv2.rectangle(frame, (8, top), (20 + text_width, top + 20), color, -1)
        cv2.putText(frame, text, (14, top + 15), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    if not track_ids:
        return frame
    names = [f"TrackID {int(track_id)}" for track_id in track_ids]
    box_width = max(cv2.getTextSize(name, font, scale, 1)[0][0] for name in names) + 40
    x, y = frame.shape[1] - box_width - 8, 8
    cv2.rectangle(frame, (x, y), (x + box_width, y + 22 * len(names) + 10), (24, 24, 24), -1)
    for index, (track_id, name) in enumerate(zip(track_ids, names)):
        baseline = y + 22 + index * 22
        cv2.circle(frame, (x + 14, baseline - 5), 5, track_color(track_id), -1, cv2.LINE_AA)
        cv2.putText(frame, name, (x + 26, baseline), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


@app.cell(hide_code=True)
def _(models):
    clip_model = mo.ui.dropdown(options=list(models), value=next(iter(models)), label="Model",
                                allow_select_none=False)
    mo.vstack([
        mo.md("""
        ## Clip previews

        Predicted spans on the holdout video. Pose keypoints are colored by TrackID. Frames inside the predicted span
        and inside ground-truth circling are labelled in the top-left corner.
        Previews are cached in `outputs/clips/<model_name>/`.
        """),
        clip_model,
    ])
    return (clip_model,)


@app.cell(hide_code=True)
def _(clip_model, holdout, predictions):
    _predicted = predictions[clip_model.value]
    mo.stop(_predicted.is_empty(), mo.md(f"No predicted spans on `{holdout}` to preview."))
    _options = {
        f"{_start:,}–{_end:,} · {(_end - _start + 1) / FPS:.1f} s": (_start, _end)
        for _start, _end in _predicted.select("start", "end").iter_rows()
    }
    clip_selection = mo.ui.dropdown(options=_options, value=next(iter(_options)),
                                    label="Predicted span", allow_select_none=False)
    clip_padding = mo.ui.number(start=0, stop=30, step=0.25, value=0, label="Padding (s)")
    mo.hstack([clip_selection, clip_padding], justify="start")
    return clip_padding, clip_selection


@app.function(hide_code=True)
def render_clip(video_id, start, end, gt_spans, output_dir, padding=0, width=648, frame_count=None):
    """Cache a pose-overlay preview of a predicted span plus padding frames.

    Each frame lists its visible TrackIDs and is marked when it falls inside
    the predicted span or a ground-truth span. Bitrate is bounded so long spans stay around 2 MB.
    """
    first = max(0, start - padding)
    last = min((frame_count or VIDEO_FRAMES[video_id]) - 1, end + padding)
    output = output_dir / f"{video_id}_{start}-{end}_pad{padding}.mp4"
    if output.exists():
        return output
    pose_path = DATA_DIR / f"{video_id}.parquet"
    if not pose_path.exists() and pose_path.name in TABLE_URLS:
        download(TABLE_URLS[pose_path.name], pose_path)
    poses = (pl.scan_parquet(pose_path)
             .filter(pl.col("FrameNum").is_between(first, last)).collect())
    groups = poses.partition_by("FrameNum", as_dict=True)
    empty = poses.head(0)
    with VideoReader(DATA_DIR / f"{video_id}.mp4") as reader:
        scale = width / reader.width
        size = (width, round(reader.height * scale / 2) * 2)
        bitrate = max(1000, min(250_000, int(12_000_000 / ((last - first + 1) / FPS))))
        output_dir.mkdir(parents=True, exist_ok=True)
        partial = output.with_suffix(".part.mp4")
        writer = imageio_ffmpeg.write_frames(
            str(partial), size, fps=FPS, pix_fmt_in="bgr24", codec="libx264",
            quality=None, macro_block_size=1, ffmpeg_log_level="error",
            output_params=["-preset", "fast", "-b:v", str(bitrate), "-maxrate", str(bitrate),
                           "-bufsize", str(2 * bitrate), "-movflags", "+faststart"],
        )
        try:
            writer.send(None)
            for frame_number, frame in reader.frames(first, last):
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                frame_poses = groups.get((frame_number,), empty)
                overlay_poses(frame, frame_poses, scale)
                labels = [(f"Frame {frame_number:,}", (40, 40, 40))]
                if start <= frame_number <= end:
                    labels.append(("Predicted circling", (199, 84, 121)))
                if any(s <= frame_number <= e for s, e in gt_spans):
                    labels.append(("Ground truth circling", (142, 155, 21)))
                track_ids = sorted(frame_poses["TrackID"].drop_nulls().to_list())
                writer.send(overlay_legend(frame, track_ids, labels))
            writer.close()
            partial.replace(output)
        finally:
            writer.close()
            partial.unlink(missing_ok=True)
    return output


@app.cell(hide_code=True)
def _(
    clip_model,
    clip_padding,
    clip_selection,
    evaluations,
    gt,
    holdout,
    predictions,
):
    _video, (_start, _end) = holdout, clip_selection.value
    _frame_count = evaluations[clip_model.value][0].filter(pl.col("video_id") == _video)["num_frames"].item()
    _padding = int(clip_padding.value * FPS)
    _preview_start, _preview_end = max(0, _start - _padding), min(_frame_count - 1, _end + _padding)
    _lanes = [
        ("Ground truth", gt, "#159b8e"),
        (clip_model.value, predictions[clip_model.value], "#7954c7"),
    ]
    _radius = max(3000, (_end - _start + 1) * 3)
    _figure = Figure(figsize=(14, 3.5), layout="constrained")
    _axes = _figure.subplots(2, 1)
    for _axis, _limits, _title in zip(
        _axes,
        ((0, _frame_count), (max(0, _start - _radius), min(_frame_count, _end + 1 + _radius))),
        ("Full video", "Around selected span"),
    ):
        for _y, (_label, _spans, _color) in zip((1, 0), _lanes):
            _axis.broken_barh([(0, _frame_count)], (_y - 0.3, 0.6), facecolors="#edf0f3")
            _axis.broken_barh(
                [(_s, _e - _s + 1) for _s, _e in
                 _spans.filter(pl.col("video_id") == _video).select("start", "end").iter_rows()],
                (_y - 0.3, 0.6), facecolors=_color,
            )
        _axis.axvspan(_preview_start, _preview_end + 1, color="#f59e0b", alpha=0.15)
        _axis.axvspan(_start, _end + 1, color="#e11d48", alpha=0.2)
        _axis.set(xlim=_limits, ylim=(-0.5, 1.5), yticks=[1, 0], yticklabels=[l for l, _, _ in _lanes],
                  xlabel="Frame number (zero-based)")
        _axis.set_title(f"{_video} · {_title}", loc="left")
        _axis.tick_params(axis="y", length=0)
        _axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        _axis.spines[["top", "right", "left"]].set_visible(False)
    _figure.legend(
        handles=[Patch(color=_color, label=_label) for _label, _, _color in _lanes]
                + [Patch(color="#f59e0b", alpha=0.4, label="preview padding"),
                   Patch(color="#e11d48", alpha=0.4, label="selected")],
        loc="outside upper right", ncol=4, frameon=False,
    )
    _buffer = BytesIO()
    _figure.savefig(_buffer, format="png", dpi=150)
    _figure.clear()
    mo.image(_buffer.getvalue(), width="100%",
             alt="Ground-truth and predicted circling spans with the selected span highlighted")
    return


@app.cell(hide_code=True)
def _(clip_model, clip_padding, clip_selection, evaluations, gt, holdout):
    _video, (_start, _end) = holdout, clip_selection.value
    mo.stop(not (DATA_DIR / f"{_video}.mp4").exists() and f"{_video}.mp4" not in VIDEO_URLS,
            mo.md(f"Preview unavailable: add `data/{_video}.mp4`."))
    mo.stop(not (DATA_DIR / f"{_video}.parquet").exists() and f"{_video}.parquet" not in TABLE_URLS,
            mo.md(f"Pose preview unavailable: add `data/{_video}.parquet`."))
    _gt_spans = gt.filter(pl.col("video_id") == _video).select("start", "end").rows()
    with mo.status.spinner(title="Rendering pose-overlay preview..."):
        _clip = render_clip(_video, _start, _end, _gt_spans, CLIPS_DIR / clip_model.value,
                            padding=int(clip_padding.value * FPS),
                            frame_count=evaluations[clip_model.value][0].filter(
                                pl.col("video_id") == _video)["num_frames"].item())
    mo.vstack([
        mo.video(str(_clip), width="80%"),
        mo.md(f"`{_clip.relative_to(ROOT)}`"),
    ])
    return


if __name__ == "__main__":
    app.run()
