# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.24.0",
#     "matplotlib>=3.11.2",
#     "polars",
# ]
# ///

import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import os
    from io import BytesIO

    import marimo as mo
    import polars as pl
    from matplotlib.figure import Figure

    from evaluation.generalizability import (FOLDS_DIR, GENERALIZABILITY_DIR, HOLDOUT_DIR, MODELS, SEED,
                                             fold_dir, fold_results, split_videos)

    MODAL_DIR = GENERALIZABILITY_DIR / "modal"
    MODAL_BATCH = os.environ.get("CIRCLING_MODAL_BATCH", "boosted-fqi-turns")
    BASELINE_MODAL_BATCH = os.environ.get("CIRCLING_BASELINE_MODAL_BATCH", "baseline-holdout")
    MATCHED_BASELINE_BATCH = "baseline-holdout-without-negatives"
    RL_MODEL = "rl_fqi_turns"
    # Live Decision Transformer with the stage-2 augmentation combination (outputs/rl_selection/augtune).
    DT_MODAL_BATCH = os.environ.get("CIRCLING_DT_MODAL_BATCH", "dt-combo")
    DT_MODEL = "rl_dt_turns_live_combo"
    BASELINE_MODELS = sorted(name for name in MODELS if not name.startswith("rl_"))

    METRICS = ("mof", "edit_score", "f1@10", "f1@25", "f1@50", "frame_precision", "frame_recall",
               "frame_f1", "frame_iou", "direction_f1", "direction_accuracy", "cycle_mae")


@app.cell(hide_code=True)
def _():
    holdout, cv_videos = split_videos()
    mo.md(f"""
    # Generalizability report

    How well each model does on a video it never trained on.

    - **Holdout.** `random.Random({SEED}).choice(...)` over the sorted annotated videos picks
      **`{holdout}`**. No fold trains or is evaluated on it. It is scored only once, in the
      final holdout table.
    - **Leave one video out.** Each of the other {len(cv_videos)} videos is the test video of one
      fold. Models train on the remaining {len(cv_videos) - 1} only (segment sampling, early stopping and
      postprocessing selection included), then predict the whole test video.
    - **Scores.** Each fold is scored on its test video with the metrics of
      `evaluation/evaluate.py`; the tables below average the folds, so every video counts equally.
      Std is across folds.

    Run folds with `evaluation/generalizability.py`; each fold is independent, so they can run as a
    Slurm array:

    ```
    python -m evaluation.generalizability --list
    python -m evaluation.generalizability --fold-index $SLURM_ARRAY_TASK_ID --data-dir <pose data>
    ```

    Pose inputs `<video>.parquet` and `<video>_pairs.parquet` are needed for every fold video;
    `--alias VIDEO=STEM` maps an annotation id to a differently named file. Results land in
    `{FOLDS_DIR.relative_to(FOLDS_DIR.parents[2])}/<test video>/`.
    """)
    return cv_videos, holdout


@app.cell(hide_code=True)
def _(cv_videos):
    import json

    _rows = []
    for _index, _video in enumerate(cv_videos):
        _path = fold_dir(_video) / "fold.json"
        _status = json.loads(_path.read_text()) if _path.exists() else {"models": {}}
        _rows.append({
            "fold": _index, "test_video": _video,
            "train_videos": ", ".join(_status.get("train_videos", [])) or "—",
            **{_name: ("✓" if (fold_dir(_video) / _entry.get("predictions", "")).is_file() else "…")
               if (_entry := _status["models"].get(_name)) else ""
               for _name in MODELS if not _name.startswith("rl_") or _name == RL_MODEL},
        })
    mo.vstack([
        mo.md("## Fold status\n\n✓ predictions written · … started, not finished · blank not run"),
        mo.ui.table(pl.DataFrame(_rows), selection=None, pagination=False),
    ])
    return


@app.cell(hide_code=True)
def _(cv_videos, holdout):
    folds = fold_results()
    _modal = fold_results(MODAL_DIR / MODAL_BATCH / "folds", nested=True)
    if not _modal.is_empty():
        _modal = _modal.filter(pl.col("model") == RL_MODEL).unique(
            subset=["model", "test_video"], maintain_order=True)
    _dt = fold_results(MODAL_DIR / DT_MODAL_BATCH / "folds", nested=True)
    if not _dt.is_empty():
        _dt = _dt.filter(pl.col("model") == DT_MODEL).unique(subset=["model", "test_video"], maintain_order=True)
        _modal = pl.concat([_modal, _dt], how="diagonal_relaxed") if not _modal.is_empty() else _dt
    if not folds.is_empty():
        folds = folds.filter(~pl.col("model").str.starts_with("rl_") | (pl.col("model") == RL_MODEL))
        if not _modal.is_empty() and _modal.filter(
            (pl.col("model") == RL_MODEL) & pl.col("standard_train_set") & pl.col("test_video").is_in(cv_videos)
        )["test_video"].n_unique() == len(cv_videos):
            folds = folds.filter(pl.col("model") != RL_MODEL)
    folds = pl.concat([
        _data.with_columns(source=pl.lit(_source))
        for _data, _source in ((folds, "fold run"), (_modal, "Modal"))
        if not _data.is_empty()
    ], how="diagonal_relaxed") if not (folds.is_empty() and _modal.is_empty()) else pl.DataFrame()
    mo.stop(folds.is_empty(), mo.md("No finished folds yet."))
    _outside = sorted(set(folds["test_video"]) - set(cv_videos))
    mo.stop(holdout in _outside, mo.md(f"**`{holdout}` is the holdout video but has fold results.**"))
    folds = folds.filter(pl.col("test_video").is_in(cv_videos))
    _leaky = folds.filter(~pl.col("standard_train_set"))["test_video"].unique().to_list()
    folds = folds.filter(pl.col("standard_train_set"))
    mo.stop(folds.is_empty(), mo.md(
        f"Only debugging folds found (not trained on the other {len(cv_videos) - 1} videos): {_leaky}."))
    metrics = [_m for _m in METRICS if _m in folds.columns and folds[_m].fill_nan(None).drop_nulls().len()]
    return folds, metrics


@app.cell(hide_code=True)
def _(cv_videos, folds, holdout, metrics):
    _scores = list(dict.fromkeys(("f1@50", "frame_f1", "frame_precision", "frame_recall", *metrics)))
    _columns = ["model", "source", "reviewed_negatives", "test_video", "pred_segments", "gt_segments",
                "wall_seconds", *_scores]
    _parts = [folds]
    _plain = GENERALIZABILITY_DIR / "xgboost_plain_fold_scores.csv"
    if _plain.exists():
        _parts.append(pl.read_csv(_plain, infer_schema_length=None).with_columns(
            source=pl.lit("plain xgboost"),
            reviewed_negatives=pl.when(pl.col("reviewed_negatives").cast(pl.String).str.to_lowercase() == "true")
            .then(pl.lit("with")).otherwise(pl.lit("without"))))
    if ISSUE19_SCORES.exists():
        # Only the two `with` configurations that no fold run has; the fold runs cover the others.
        _parts.append(pl.read_csv(ISSUE19_SCORES, infer_schema_length=None).filter(
            pl.col("scope").eq("seven-fold") & pl.col("reviewed_negatives")
            & pl.col("model").is_in(["xgboost_pose_pair", "xgboost_pairmotion"])
        ).with_columns(source=pl.lit("issue-19 run"), reviewed_negatives=pl.lit("with")))
    _rule = GENERALIZABILITY_DIR / "rule_based_scores.csv"
    if _rule.exists():
        _parts.append(pl.read_csv(_rule, infer_schema_length=None)
                      .with_columns(source=pl.lit("rule-based"), reviewed_negatives=pl.lit("n/a")))
    for _setting in ("with", "without"):
        for _path in sorted((GENERALIZABILITY_DIR / "shared_features" / f"run_{_setting}"
                             / "experiments" / "lovo").glob("*/results.csv")):
            _parts.append(pl.read_csv(_path).rename({"variant": "model", "video": "test_video"})
                          .with_columns(source=pl.lit("shared features"), reviewed_negatives=pl.lit(_setting)))
    _all = pl.concat([_part.select([pl.col(_c) if _c in _part.columns else pl.lit(None).alias(_c)
                                    for _c in _columns]) for _part in _parts], how="vertical_relaxed")
    _all = _all.with_columns(pl.col(_scores).cast(pl.Float64).fill_nan(None))
    _keys = ["model", "source", "reviewed_negatives"]
    results = _all.filter(pl.col("test_video").is_in(cv_videos)).sort(*_keys, "test_video")
    _holdout = _all.filter(pl.col("test_video") == holdout).select(
        *_keys, pl.col("f1@50").alias(f"f1@50_{holdout}"), pl.col("frame_f1").alias(f"frame_f1_{holdout}"))
    combined = (
        results.group_by(_keys)
        .agg(pl.len().alias("folds"),
             *[pl.col(_m).mean() for _m in _scores],
             pl.col("f1@50").std().alias("f1@50_std"), pl.col("frame_f1").std().alias("frame_f1_std"),
             pl.col("pred_segments").sum(), pl.col("gt_segments").sum(),
             pl.col("wall_seconds").mean().round(0).alias("mean_wall_s"))
        .join(_holdout, on=_keys, how="left")
        .with_columns(complete=pl.col("folds") == len(cv_videos))
        .select(*_keys, "folds", "f1@50", "f1@50_std", "frame_f1", "frame_f1_std", "frame_precision",
                "frame_recall", f"f1@50_{holdout}", f"frame_f1_{holdout}", "pred_segments", "gt_segments",
                *[_m for _m in _scores if _m not in ("f1@50", "frame_f1", "frame_precision", "frame_recall")],
                "mean_wall_s", "complete")
        .sort(["complete", "f1@50"], descending=True)
    )
    mo.vstack([
        mo.md(f"""
        ## Results on unseen test videos

        One row for each model and reviewed-negatives setting, highest mean F1@50 first. Each score
        is the mean over the {len(cv_videos)} folds; `_std` is the standard deviation across folds.
        A model is `complete` when all {len(cv_videos)} folds have finished. The rows come from
        runs on the same folds:

        - **Modal.** Boosted Fitted Q-Iteration with turns features (`rl_fqi_turns`), trained with
          reviewed hard negatives and standard settings. It was selected from the existing seven-fold
          Boosted FQI results, where turns features scored 0.792 and pair-motion features scored 0.711.
          The final test uses the separate holdout.
        - **Modal, live Decision Transformer.** `rl_dt_turns_live_combo` is the causal (live) Decision
          Transformer of `models/rl_deep` with the stage-2 augmentation set of `outputs/rl_selection/augtune`.
          Each training video gets a mirrored copy and 2 randomly transformed copies. The transforms are:
          fish 1 and 2 exchanged, playback speed changed, short one-fish gaps added, and Gaussian noise
          added. On the six-video development check it scored F1@50 0.800 and 0.798 (two seeds). It ran
          on an L40S GPU, with reviewed hard negatives.
        - **fold run.** `evaluation/generalizability.py` as a Slurm array on PACE.
          `reviewed_negatives` is the setting `fold.json` records for each model (`unknown` when
          the record predates it). The current `xgboost_*` train CLIs add the reviewed negatives by
          default; `lrcv_*` and ActionFormer have no such option. `mean_wall_s` is the mean seconds
          for one fold: training on the fold's training videos plus scoring the test video, without
          shared feature preparation.
          `rl_fqi_*` is the offline reinforcement-learning agent of `models/rl_fqi` (Boosted Fitted
          Q-Iteration, trained on the fold's whole training videos with the reviewed negatives). It
          labels 0.5 s steps and outputs spans directly, so no threshold or minimum span length is
          applied after it. `rl_fqi_turns` uses the `turns` features of `lrcv_turns` and
          `xgboost_turns`; `rl_fqi_pairmotion` uses `pairmotion`.
          The `with` row of `xgboost_turns` is a separate array of the same runner (PACE job 7402059,
          `turns_reduced/folds`).
        - **issue-19 run.** `xgboost_pose_pair` and `xgboost_pairmotion` with reviewed negatives, from
          the matched with/without comparison of issue 19 (`xgboost_hard_negative_comparison.csv`).
          The same runner trained these folds; only their per-fold scores are kept.
        - **rule-based.** `models/rule_based/predict.py`: the refined rule of
          `models/rule_based/detector.py` (pair closer than 160 px; start at 0.75 turns in 4 s, continue
          above 0.4 turns; pauses under 3 s joined; spans of 2 s or more). It has no training step, so
          the score of a fold is its score on the test video, and `reviewed_negatives` is `n/a`. Its
          thresholds were set on `0031_vid`. Annotators could start from candidate spans of a
          different rule that uses similar signals (pair distance and orbital rotation; see
          `ground_truth_annotations/README.md`). Both can make its scores higher.
        - **plain xgboost.** `models/xgboost` (`train.py --skip-full-video`, then `predict.py`).
          `with`: the frames in `hard_negatives_annotated.csv` are added as training rows with label
          0 and weight 1.
        - **shared features.** The twelve `xgb_*` variants of `experiments/shared_features/lovo.py`
          (`lovo_folds.sbatch`). The training rows are all frames where the closest pair survives the
          rule-based cleaning, with no segment sampling. Frames without a valid pair count as not
          circling. XGBoost has 300 trees, depth 4, learning rate 0.08 and no early stopping. The
          threshold and minimum span length are chosen on out-of-fold scores from 4 contiguous
          blocks in each training video (300-frame buffer), then a centered 30-frame majority vote
          is applied. `with`: the reviewed-negative frames are already rows; they get weight 2.

        **`{holdout}` columns** are the final test: one model trained on all {len(cv_videos)} fold
        videos. The final Modal scores appear below the fold chart.
        """),
        mo.ui.table(combined, selection=None, pagination=False),
    ])
    return combined, results


@app.cell(hide_code=True)
def _(combined, results):
    from matplotlib.lines import Line2D

    _colors = {"with": "#7954c7", "without": "#2a9d8f", "unknown": "#9ca3af", "n/a": "#d97706"}
    _markers = {"fold run": "o", "rule-based": "D", "plain xgboost": "s", "shared features": "^", "Modal": "P"}
    _rows = combined.sort("f1@50", descending=False, nulls_last=False)
    _figure = Figure(figsize=(10, 0.32 * _rows.height + 1.6), layout="constrained")
    _axis = _figure.subplots()
    for _y, (_model, _source, _setting, _mean) in enumerate(
            _rows.select("model", "source", "reviewed_negatives", "f1@50").iter_rows()):
        _scores = results.filter((pl.col("model") == _model) & (pl.col("source") == _source)
                                 & (pl.col("reviewed_negatives") == _setting))["f1@50"].to_list()
        _axis.scatter(_scores, [_y] * len(_scores), color=_colors[_setting], marker=_markers[_source],
                      alpha=0.55, s=24, zorder=3)
        _axis.plot([_mean, _mean], [_y - 0.3, _y + 0.3], color="#1f2937", linewidth=2.5, zorder=4)
    _labels = [f"{_m} ({_s})" for _m, _s in _rows.select("model", "reviewed_negatives").iter_rows()]
    _axis.set(yticks=range(len(_labels)), yticklabels=_labels, xlim=(0, 1), ylim=(-0.7, len(_labels) - 0.3),
              xlabel="F1@50 on the unseen test video (dots: folds · bar: mean)")
    _axis.grid(axis="x", color="#e5e7eb")
    _axis.spines[["top", "right", "left"]].set_visible(False)
    _axis.tick_params(axis="y", length=0)
    _handles = ([Line2D([], [], color=_c, marker="o", linestyle="",
                        label="no training" if _s == "n/a" else f"{_s} reviewed negatives")
                 for _s, _c in _colors.items()]
                + [Line2D([], [], color="#6b7280", marker=_m, linestyle="", label=_s) for _s, _m in _markers.items()])
    _figure.legend(handles=_handles, loc="outside lower center", ncols=4, frameon=False)
    _buffer = BytesIO()
    _figure.savefig(_buffer, format="png", dpi=150)
    mo.vstack([
        mo.md("### Spread across test videos\n\nOrdered by mean F1@50, highest at the top. "
              "Color: reviewed-negatives setting. Marker: source run."),
        mo.image(_buffer.getvalue(), width="80%", alt="Per-fold F1@50 for each model, ordered by mean"),
        mo.accordion({"Per-fold scores (one row for each model, setting and test video)":
                      mo.ui.table(results.drop("wall_seconds"), selection=None, pagination=False)}),
    ])
    return


@app.cell(hide_code=True)
def _(combined, holdout):
    _modal = fold_results(MODAL_DIR / MODAL_BATCH / "holdout", final=True, nested=True)
    if not _modal.is_empty():
        _modal = _modal.filter(pl.col("model") == RL_MODEL).unique(
            subset=["model", "test_video"], maintain_order=True)
    _baselines = pl.concat([
        fold_results(MODAL_DIR / _batch / "holdout", final=True, nested=True)
        for _batch in (BASELINE_MODAL_BATCH, MATCHED_BASELINE_BATCH)
    ], how="diagonal_relaxed")
    if not _baselines.is_empty():
        _baselines = _baselines.filter(pl.col("model").is_in(BASELINE_MODELS)).unique(
            subset=["model", "test_video", "reviewed_negatives"], maintain_order=True)
    _dt = fold_results(MODAL_DIR / DT_MODAL_BATCH / "holdout", final=True, nested=True)
    if not _dt.is_empty():
        _dt = _dt.filter(pl.col("model") == DT_MODEL).unique(subset=["model", "test_video"], maintain_order=True)
    _local = fold_results(HOLDOUT_DIR, final=True)
    if not _local.is_empty():
        _local = _local.filter(pl.col("model").is_in([RL_MODEL, *BASELINE_MODELS]))
    _parts = [
        _rows.with_columns(source=pl.lit(_source))
        for _rows, _source in ((_modal, "Modal"), (_dt, "Modal"), (_baselines, "Modal"), (_local, "local"))
        if not _rows.is_empty()
    ]
    _historical = combined.filter(pl.col(f"f1@50_{holdout}").is_not_null()).select(
        "model", "source", "reviewed_negatives",
        pl.when(pl.col("source") == "rule-based").then(0).otherwise(7).alias("train_videos"),
        pl.col(f"f1@50_{holdout}").alias("f1@50"), pl.col(f"frame_f1_{holdout}").alias("frame_f1"),
    )
    if not _historical.is_empty():
        _parts.append(_historical)
    _columns = ["model", "source", "train_videos", "reviewed_negatives", "f1@50", "frame_f1"]
    _scores = pl.concat(_parts, how="diagonal_relaxed").sort("f1@50", descending=True) if _parts else pl.DataFrame()
    _table = (mo.ui.table(_scores.select(_columns), selection=None, pagination=False)
              if not _scores.is_empty() else mo.md("The final holdout results are pending."))

    _keys = ["model", "source", "reviewed_negatives"]
    _registered = {"fold run": "registered", "Modal": "registered", "local": "registered"}
    _normalize_source = pl.col("source").replace(_registered)
    _expected = combined.select(_keys).with_columns(_normalize_source).unique()
    _missing = _expected
    if not _scores.is_empty():
        _available = _scores.filter(pl.col("f1@50").is_finite()).select(_keys)
        _missing = _expected.join(_available.with_columns(_normalize_source), on=_keys, how="anti")
    _coverage = (f"**{_expected.height - _missing.height} of {_expected.height}** configurations from the "
                 "seven-fold table have a final holdout score with the same reviewed-negatives setting.")
    if not _missing.is_empty():
        _coverage += " Missing " + ", ".join(
            f"`{_model}` ({_source}, {_setting})" for _model, _source, _setting
            in _missing.sort(_keys).iter_rows()) + "."
    _fqi_cv = combined.filter((pl.col("model") == RL_MODEL) & pl.col("complete")).head(1)
    _fqi_summary = "Boosted FQI holdout results are pending."
    if not _modal.is_empty():
        _fqi_summary = (f"**Boosted FQI with turns features** scored **{_modal['f1@50'][0]:.3f} F1@50** "
                        f"and **{_modal['frame_f1'][0]:.3f} frame F1** on `{holdout}`.")
        if not _fqi_cv.is_empty():
            _fqi_summary += (f" Its seven development folds averaged **{_fqi_cv['f1@50'][0]:.3f} F1@50** "
                             f"with SD **{_fqi_cv['f1@50_std'][0]:.3f}**.")
    _dt_cv = combined.filter((pl.col("model") == DT_MODEL) & pl.col("complete")).head(1)
    _dt_summary = "Live Decision Transformer holdout results are pending."
    if not _dt.is_empty():
        _dt_summary = (f"**The live Decision Transformer with combined augmentation** scored "
                       f"**{_dt['f1@50'][0]:.3f} F1@50** and **{_dt['frame_f1'][0]:.3f} frame F1** on `{holdout}`.")
        if not _dt_cv.is_empty():
            _dt_summary += (f" Its seven development folds averaged **{_dt_cv['f1@50'][0]:.3f} F1@50** "
                            f"with SD **{_dt_cv['f1@50_std'][0]:.3f}**.")
    _done = _baselines["model"].unique().to_list() if not _baselines.is_empty() else []
    _pending = sorted(set(BASELINE_MODELS) - set(_done))
    _status = f"Modal holdout results are available for **{len(_done)} of {len(BASELINE_MODELS)}** registered baselines."
    if _pending:
        _status += " Still pending are " + ", ".join(f"`{_name}`" for _name in _pending) + "."
    mo.vstack([
        mo.md(f"## Final holdout performance on `{holdout}`\n\n"
              "Trainable models fit all seven cross-validation videos before predicting the holdout. "
              "The rule-based baseline has no training step.\n\n"
              f"{_fqi_summary}\n\n{_dt_summary}\n\n{_status}\n\n{_coverage}"),
        _table,
    ])
    return


@app.cell(hide_code=True)
def _(holdout):
    _curves = []
    for _phase in ("folds", "holdout"):
        for _path in sorted((MODAL_DIR / DT_MODAL_BATCH / _phase).glob(f"*/*/{DT_MODEL}/training_curve.csv")):
            _curves.append((_path.parents[1].name, pl.read_csv(_path)))
    mo.stop(not _curves, mo.md("## Live Decision Transformer training curves\n\nNo training curves yet."))
    _curves.sort(key=lambda _item: (_item[0] == holdout, _item[0]))
    _columns = 4
    _rows = -(-len(_curves) // _columns)
    _figure = Figure(figsize=(3.2 * _columns, 2.5 * _rows + 0.6), layout="constrained")
    _axes = _figure.subplots(_rows, _columns, sharex=True, sharey=True, squeeze=False).ravel()
    _series = (("train_eval_loss", "training videos", "#257de0"), ("heldout_loss", "held-out test video", "#f47230"))
    for _axis, (_video, _curve) in zip(_axes, _curves):
        for _key, _label, _color in _series:
            _axis.plot(_curve["update"], _curve[_key], color=_color, linewidth=2, label=_label)
        _axis.set_title(f"{_video} (final holdout)" if _video == holdout else f"fold: {_video}", loc="left",
                        fontsize=9)
        _axis.grid(color="#e5e7eb", linewidth=0.8)
        _axis.spines[["top", "right"]].set_visible(False)
        _axis.tick_params(labelsize=8)
    for _axis in _axes[len(_curves):]:
        _axis.set_visible(False)
    _figure.supxlabel("training update", fontsize=9)
    _figure.supylabel("weighted cross-entropy", fontsize=9)
    _figure.legend(handles=_axes[0].get_lines(), loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    _buffer = BytesIO()
    _figure.savefig(_buffer, format="png", dpi=150)
    _summary = pl.DataFrame([
        {"test_video": _video, "train_loss_start": _curve["train_eval_loss"][0],
         "train_loss_end": _curve["train_eval_loss"][-1], "heldout_loss_start": _curve["heldout_loss"][0],
         "heldout_loss_min": _curve["heldout_loss"].min(),
         "update_at_min": _curve["update"][_curve["heldout_loss"].arg_min()],
         "heldout_loss_end": _curve["heldout_loss"][-1]}
        for _video, _curve in _curves
    ])
    mo.vstack([
        mo.md(f"""
        ## Live Decision Transformer training curves

        `{DT_MODEL}`, one panel for each run. Every 250 updates, the model scored the same fixed windows
        in evaluation mode (no dropout): 512 windows from the training videos (with their augmented
        copies) and 512 windows from the run's test video. The windows were drawn the same way as the
        training windows. The loss is the training loss, the weighted cross-entropy of the labels. The
        test-video loss was only recorded. It did not stop training or choose a model, and the check
        windows did not change the training draws.
        """),
        mo.image(_buffer.getvalue(), width="90%",
                 alt="Training and held-out loss against training update for each fold and the final holdout"),
        mo.ui.table(_summary, selection=None, pagination=False),
    ])
    return


if __name__ == "__main__":
    app.run()
