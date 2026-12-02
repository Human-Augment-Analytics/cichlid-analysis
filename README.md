# cichlid-analysis

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed, then run from the repository root:

```sh
uv sync --locked
```

`uv sync` installs the locked dependencies and the required Python version. Open the
local URL printed by marimo to use the notebook. `model_performance_report.py` evaluates
the final holdout predictions on `0028_vid` in `outputs/generalizability/`. On first launch it downloads the pose and
pair Parquet files into `data/` (about 260 MB per video). Clip previews stream only the frames
they need from the source videos (about 13 s to start, then cached in `outputs/clips/`); a video
already in `data/` is used instead. Scripts that scan whole videos still need local copies.

```sh
uv run marimo edit model_performance_report.py
```
You can edit the marimo notebook from the browser with the above command, or just work on it in
VSCode with the Marimo extension, just like Jupyter.

## Generalizability report

The Marimo notebook compares seven leave-one-video-out folds and the final
evaluation on the seeded holdout, `0028_vid`. The checked-in predictions and
historical score tables let you regenerate the report without the pose data.

```sh
uv run marimo edit generalizability_report.py
uv run marimo export html generalizability_report.py -o outputs/reports/generalizability_report.html -f
```

To rerun training on Modal, configure the Modal CLI and use a workspace volume
named `cichlid-rl-runs`. Upload the pose and pair Parquet files for all eight
annotated videos to `/generalizability-inputs` on that volume using their
annotation video IDs as filenames. The aliases in `evaluation/generalizability.py`
map the original stems to those IDs. Each job writes its predictions and split
metadata to the volume and copies them to the local report inputs on completion.

```sh
uv run --with modal==1.6.4 modal run --detach modal_runs/generalizability.py --batch boosted-fqi-turns
BASELINES=$(uv run python -c 'from evaluation.generalizability import MODELS; print(",".join(name for name in MODELS if not name.startswith("rl_")))')
uv run --with modal==1.6.4 modal run --detach modal_runs/generalizability.py \
  --batch baseline-holdout --phase holdout --models "$BASELINES"
uv run --with modal==1.6.4 modal run --detach modal_runs/generalizability.py \
  --batch baseline-holdout-without-negatives --phase holdout --without-reviewed-negatives \
  --models xgboost_pairmotion,xgboost_pose_pair,xgboost_turns
```

## Repository layout

- `data/`: video and parquet files
- `outputs/`: generated artifacts, model files, etc
  - `outputs/predictions/<model_name>/<video_id>.csv`: predicted circling spans, one file per
    video (`VideoID`, `StartFrame`, `EndFrame`, plus any model-specific columns).
- `ground_truth_annotations/`: annotation workflow, finalized intervals, and supporting notebooks.
- `feature_engineering/`: reusable feature pipelines. Each feature group has its own package,
  documentation, checked-in sample data, and ignored generated outputs.
- `tests/`: regression tests for the model feature, span and evaluation functions.
- `evaluation/`: library for action segmentation evaluation
- `experiments/shared_features/`: leave-one-video-out comparison of feature sets and
  learners on the shared pair-motion features (additive; the `models/` detectors are
  unchanged). See [experiments/README.md](experiments/README.md).
- `models/logistic_regression/`: frame-level logistic regression: features, training,
  per-frame scoring and post-processing into sustained spans.
- `models/rule_based/`: rule-based detector (closest-pair distance plus rotation) and the
  data-cleaning rules and notebook it relies on.
- `models/xgboost/`: marimo training notebook using centered 121-frame windows of
  the cleaned rule-based distance and rotation features, with 70/30 holdout and full-video evaluation.
- `model_performance_report.py`: final holdout metrics on the seeded holdout video (`0028_vid`)
  for every model run in `outputs/generalizability/`, using the functions from
  `evaluation/evaluate.py`, plus pose-overlay clip previews of the predicted spans.
- `models/mstcn_dlc2action/`: MS-TCN action segmentation (DLC2Action) on pose, pair features
  and DINOv2 crop embeddings
- `models/rl_fqi/`: offline reinforcement-learning agent (Boosted Fitted Q-Iteration) that labels
  0.5 s steps and outputs spans directly, without span post-processing rules.
- `models/rl_deep/`: the same decision process learned with PPO and DDPG (PyTorch) in a replay
  environment of the annotated videos.
- `merged_spans_review.py`: review ground-truth circling spans against the source video,
  with buffered pose-overlay previews (drawing functions imported from
  `model_performance_report.py`).

### Logistic regression

The committed model is `outputs/circling_baseline/model.joblib`. To retrain it (writes the
model, metrics and report to `outputs/circling_baseline/`):

```sh
uv run python -m models.logistic_regression.train
```

To score every frame (cached in `outputs/circling_baseline/scores/`) and write the
predicted spans to `outputs/predictions/logistic_regression/`:

```sh
uv run python -m models.logistic_regression.predict [--threshold 0.5] [--min-seconds 7.5] [--min-fraction 0.9]
```

### Rule-based detector

```sh
uv run marimo edit models/rule_based/detector.py       # detector and results
uv run marimo edit models/rule_based/data_cleaning.py  # tracking artifacts removed first
```

Running the detector (`uv run python models/rule_based/detector.py`, or opening it in
marimo) writes its episodes to `outputs/predictions/rule_based/`.

### XGBoost

```sh
uv run marimo edit models/xgboost/notebook.py
```

The notebook samples all positive centers plus nearby negative frames, trains on
70% of the sampled rows, evaluates the 30% holdout, and scores both full videos.
It writes artifacts to `outputs/xgboost/` and standard prediction CSVs to
`outputs/predictions/xgboost/`. On macOS, run `brew install libomp` first.
See [models/xgboost/README.md](models/xgboost/README.md) for feature and evaluation details.

### Reinforcement-learning agent

```sh
uv run python -m models.rl_fqi.train     # outputs/rl_fqi_pairmotion/
uv run python -m models.rl_fqi.predict   # outputs/predictions/rl_fqi_pairmotion/
```

The agent trains on complete videos with the `pairmotion` features. Its rewards penalize short,
split and misplaced spans, so no threshold or minimum-length rule is applied after it. See
[models/rl_fqi/README.md](models/rl_fqi/README.md).

PPO and DDPG agents on the same decision process (see [models/rl_deep/README.md](models/rl_deep/README.md)):

```sh
uv run python -m models.rl_deep.train --algorithm ppo    # or ddpg
uv run python -m models.rl_deep.predict --algorithm ppo
```

### Pair-motion feature pipeline

`feature_engineering/pair_motion/` creates a frame-level pair table. It covers
body-length-normalized distance, facing, speed and closing rate, angular movement
(orbital and heading rates, corotation), and 0.5, 1, 2 and 4 s window summaries
(close fraction, orbit turns, mean distance). It discovers matching
`<video>.parquet` and `<video>_pairs.parquet` inputs in `data/`; they are local
inputs and are not committed.

```sh
uv run python -m feature_engineering.pair_motion.build_features --data-dir data
```

The full table is written to `outputs/pair_motion/` (ignored). Feature definitions,
quality checks, and parameters are documented alongside the pipeline. The build
also regenerates a small committed sample CSV. See [feature_engineering/pair_motion/README.md](feature_engineering/pair_motion/README.md).

Pair-motion model variants use these feature definitions through
`models/common/pair_motion.py`; `feature_groups.py` lists the columns by group.

### MS-TCN

The default feature set is `pairmotion`. Use `--features pairemb` for pose/pair
features with DINOv2 embeddings (see `--help` for the other feature sets).

```sh
uv run python -m models.mstcn_dlc2action.train
uv run python -m models.mstcn_dlc2action.predict [--threshold 0.5] [--min-seconds 7.5] [--min-fraction 0.9]
```

### Shared-feature experiments

`experiments/shared_features/` scores these features, and the existing models' feature
sets, with leave-one-video-out validation (each video held out once) using the
same `evaluation/` metrics and the same `outputs/predictions/<name>/` format.

```sh
uv run python -m experiments.shared_features.dataset --data-dir ~/Downloads
uv run python -m experiments.shared_features.lovo --variants all
```

See [experiments/README.md](experiments/README.md) for the protocol, variants and results.

## Tests

Run the regression suite and visualization tests from the repository root:

```sh
uv run --with pytest pytest tests visualization/test_export_video.py visualization/test_live.py
```

CI (`.github/workflows/ci.yml`) runs the lightweight repository checks on every
pull request. Run them locally before pushing:

```sh
uv lock --check                 # uv.lock is valid and matches pyproject.toml
uvx ruff@0.14.0 check .         # unused imports and syntax errors (e.g. conflict markers)
python scripts/check_repo.py    # conflict markers, pasted-twice doc lines, committed/ignored claims
uv run --no-project --with pytest pytest tests/test_repo_checks.py
```
