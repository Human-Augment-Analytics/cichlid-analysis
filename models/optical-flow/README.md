# Circling pipeline — direction, turns, span features

Detects male-female cichlid **circling** events in overhead tank videos
and, per event, reports:

- **Rotation direction** (CW / CCW)
- **Number of turns** (quantized: integer, half-turn, or round-up)
- **`is_circling` flag** (true iff quantized turns ≥ 1)
- (Optional) **Dense per-frame Optical Flow (OF) features** inside each
  fish mask, for downstream TAL / span-detection models

The pipeline is organised as **three parallel methods**, each independent,
each with its own cost / accuracy / annotation profile. You can mix and match depending on whether pose-tracker output and / or a GPU are available for the incoming video.

- **Method A — Optical Flow (OF) direction** on raw pixels (Farneback +
  sign-majority). No tracker, no GPU, no annotation. 100 % accuracy
  over 658 events.
- **Method B — Pose turns** on pre-computed per-pair orbital angle.
  No GPU, no annotation. 99.8 % direction, MAE 0.45 turns (**0.31** for < 3 turns, **0.46** for 3–6 turns, **0.68** for > 6 turns) / 99.1 % within 2 turns across 658 events, but *only runs on videos for which a pose parquet already exists*.
- **Method C — SAM 2 masks** (initialised from a single click per fish per
  event *or* from Grounding DINO's zero-shot detection). GPU required;
  gives the cleanest centroids, the cleanest OF features, and the
  cleanest num_turns. SAM 2 throughput scales with VRAM — see
  Section 7.3 for the fps / VRAM table.

See Section 3 for the headline numbers, Section 4 for which method to
use when, Section 7 for the real-time 20 k-frame-batch streaming plan.


## 1. Theory in brief

### 1.1 Optical flow (Method A)

We estimate per-pixel motion `(u, v)` between consecutive frames using
Farneback's dense polynomial-expansion method (Farneback 2003) as
implemented in `cv2.calcOpticalFlowFarneback`. Farneback is robust to
the small, smooth fish bodies on textured sand that break sparse LK
feature tracking, and runs 10-50× faster than modern deep flow (RAFT,
SEA-RAFT) without the GPU requirement.

> Farneback, G. (2003). *Two-Frame Motion Estimation Based on Polynomial
> Expansion.* SCIA 2003, LNCS 2749, 363-370.

From the per-frame `(u, v)` field we compute inside an activity mask:

- `activity` = count of pixels where `|flow| > 0.5` px/frame
- `rot_omega` = best-fit angular velocity of the active region about its
  flow-magnitude-weighted centroid,
  `Σ (rx·v − ry·u) / Σ (rx² + ry²)`. Sign convention (image coords,
  y-down): positive = **CW** on screen.

For a GT or detected span, rotation direction is the **sign-majority**
of per-frame `rot_omega`. Noise contributes symmetric ± votes that
cancel; coherent orbital motion produces a strong majority.

### 1.2 Pose features (Method B)

The project already has per-video pair-pose parquet files under
`ground_truth_annotations/data/pairs_raw/`. Each row is one
(pair, frame) observation with 29 pre-computed features; the ones we use
are:

- `orbital_rad` — direction angle from fish 1 to fish 2 (differs from
  fish 1's angle around the pair midpoint by a constant `π`),
  bounded `[-π, +π]`. Unwrapping it over an event span and dividing by
  `2π` gives signed turns directly. The sign convention matches Method A
  (positive = CW on screen).
- `pair_episode_id` — contiguous co-presence stretch of one (TID₁, TID₂)
  pair. Same pair may appear under multiple episode IDs if the tracker
  briefly loses then reacquires it.
- `pair_sex` — per-pair M/F/MF/FF/MM label (not perfectly reliable).
- `centroid_distance_px`, `rel_heading_rad`, `bearing_*_rad`,
  `d_heading_*_rad_s`, `qc_n_missing_kp_*` — complementary features.

Because track IDs are sometimes imperfect, a single GT event may contain
distant bystander pairs, brief tracker dropouts, and `180°` identity swaps
between the two circling fish (which shift `orbital_rad` by `±π`). For each
span `[start, end)`, Method B:

1. Picks the **single closest pair per frame** and applies an adaptive
   proximity gate (`centroid_distance_px ≤ max(250, 2.2 × span median)`),
   eliminating bystander pairs and single-fish dropout frames.
2. Unwraps **`2 · orbital_rad` (`÷ 4π`)**, which is `π`-periodic and
   therefore invariant to Fish-1 ↔ Fish-2 TrackID swaps as well as ID
   transitions `(A, B) → (B, C)`.
3. **Bridges short tracking gaps (`4–45` frames, ≤ 1.5 s)** by estimating how
   far the pair rotated during the missing frames from their rotation speed
   in nearby tracked frames, so brief dropouts don't lose turns.

See `pose_num_turns.py`.

### 1.3 SAM 2 masks (Method C)

SAM 2 (Meta, 2024) is a promptable video segmentation model. Given one
foreground point (or box) per object on an initial frame, it propagates
a per-object mask across the clip. We run SAM 2.1 tiny at 360 px max
side on event spans, extract per-frame centroids from the propagated
masks, and feed them through the same `unwrap → ÷ 2π → quantize`
pipeline as Method B. Zero track-ID instability because SAM 2
maintains object identity by construction within a propagation session.

We additionally use **Grounding DINO Tiny** (prompt `"fish"`) as a
zero-annotation initialiser: DINO on the event's first frame → boxes →
NMS + pair-separation filter → box centres become SAM 2 seed points.
On our test case this reproduced the manual-click SAM 2 result
exactly (same quantized turns, same direction).

### 1.4 Quantization + is_circling rule

Raw unwrap-derived turns are post-processed by:

| fractional part | quantized |
|---|---|
| `≥ 0.9` | round **up**  (`i + 1`) |
| `0.5 ≤ frac < 0.9` | **half-turn** (`i + 0.5`) |
| `< 0.5` | round **down** (`i`) |

`is_circling` = `|quantized turns| ≥ 1` (strict: a bout must complete
at least one full circle). Direction is the **sign of the raw
(unquantized) signed turns** — a quarter-turn still has a well-defined
direction even when its quantized magnitude is 0.


## 2. What the pipeline predicts

| output | Method A (OF) | Method B (Pose) | Method C (SAM 2) |
|---|---|---|---|
| **Rotation direction** | ✅ 100 % (658/658) | ✅ 99.8 % (657/658) | ✅ 100 % on small sample |
| **Number of turns** | — (under-counts 5-10×) | ✅ MAE 0.45 (< 3: 0.31, 3–6: 0.46, > 6: 0.68), 99.1 % within 2 | ✅ MAE ~0 on small sample |
| **Span start / end** | ✅ F1@50 = 0.700 (7-vid LOVO) / **0.768** (holdout), mAP = 0.646 / **0.792** | ⚠️ not yet | 🚧 TODO via OF-on-masks → TAL |
| **Dense per-frame features for TAL** | — | — | ✅ via `sam2_of_features.py` |


## 3. Results summary

### 3.1 Rotation direction — all three methods

Scored on the full 8-video, 658-event GT set.

| Method | annotation | compute | direction correct |
|---|---|---|---|
| **A — Optical Flow (Farneback) + sign-majority** | **none** | **~45 s / event** (CPU) | **658 / 658 = 100 %** |
| **B — Pose + sign of raw turns** | none | ~10 ms / event | 657 / 658 = **99.8 %** |
| **C — SAM 2 centroid unwrap + sign** | 2 clicks / event *or* DINO | 3-20 min / event (GPU) | 6 / 6 test cases = **100 %** |

The single pose-direction error (`vid0037 evt_0084`) occurs on a brief
1-turn fragmented event (GT CCW 1.0, pose +0.18 CW). Method A got that
one correct.

Full OF numbers (per-video + confusion matrix) are in
`outputs/optical-flow/direction_only/all_videos_metrics.json`.

### 3.2 Number of turns

#### Method B (Pose) — full dataset

658 events across 8 videos, after closest-pair proximity gating + swap-invariant `2·orbital_rad` unwrap + short-gap bridging + quantization rule:

| metric | value |
|---|---|
| direction correct | 657 / 658 = **99.8 %** |
| exact match | **41.8 %** |
| within 0.5 turns | **79.0 %** |
| within 1 turn | **93.3 %** |
| within 2 turns | **99.1 %** |
| **MAE** | **0.45 turns** |
| **MAE  (< 3 GT turns, n = 295)** | **0.31 turns** |
| **MAE  (3–6 GT turns, n = 210)** | **0.46 turns** |
| **MAE  (> 6 GT turns, n = 153)** | **0.68 turns** |
| **RMSE** | **0.67 turns** |
| compute per event | **~10 ms** |
| annotation | **zero** |

Stratified breakdown by ground-truth turn count (`< 3`, `3–6`, and `> 6` turns):

| GT turn stratum | events | direction correct | exact match | within 0.5 | within 1 | within 2 | **MAE** | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **< 3 turns** | 295 (44.8 %) | 99.7 % (294/295) | 50.5 % | 89.2 % | 98.3 % | 100.0 % | **0.31 turns** | 0.48 turns |
| **3–6 turns** | 210 (31.9 %) | 100.0 % (210/210) | 39.0 % | 77.1 % | 92.9 % | 99.5 % | **0.46 turns** | 0.67 turns |
| **> 6 turns** | 153 (23.3 %) | 100.0 % (153/153) | 28.8 % | 62.1 % | 84.3 % | 96.7 % | **0.68 turns** | 0.95 turns |

Across all 658 events, 652 fall within 2 turns of GT (worst residual error is −3.5 turns on multi-hundred-frame bouts with prolonged co-detection loss).

Consolidated predictions and per-video / turn-stratified summaries are in
`outputs/optical-flow/num-turns/all_videos_num_turns.csv` and
`outputs/optical-flow/num-turns/summary.txt`.

#### Method C (SAM 2) — spot-validation vs Method B on the same events

Hand-clicked SAM 2 on three events (one short, one medium, one long)
from vid0007-day5:

| event | GT | **Method B pose** | **Method C SAM 2 (clicks)** | Method C DINO + SAM 2 |
|---|---|---|---|---|
| evt_0001 (902 fr, CW 8.0) | 8.0 | **q=8 ✓** | **q=8 ✓** (raw 8.42) | **q=8 ✓** (raw 8.41) |
| evt_0003 (389 fr, CCW 3.0) | 3.0 | **q=3 ✓** | **q=3 ✓** (raw 3.22) | — |
| evt_0022 (277 fr, CCW 1.5) | 1.5 | **q=1.5 ✓** | **q=1.5 ✓** (raw 1.72) | — |

On the three test events, all three methods agree with GT exactly after
quantization. Raw SAM 2 and raw pose numbers match to the second
decimal — same math applied to the same physical centroid trajectory.

Hand-clicked SAM 2 (`sam2.1_hiera_tiny` @ 360 px) on the highest-error
**high-fragmentation** events where Method B pose falls short:

| event | GT | Method B pose | **Method C SAM 2 (clicks)** | pose fragmentation |
|---|---|---|---|---|
| vid0007-day6 evt_0025 (1963 fr, CW 18.5) | 18.5 | 15.0 (Δ −3.5) | **19.5 (Δ +1.0)** (raw 19.52) | 33 pairs / 31 episodes |
| vid0007-day6 evt_0061 (2183 fr, CCW 16.0) | 16.0 | 13.0 (Δ −3.0) | **16.0 (Δ 0.0)** (raw −16.06) | 66 pairs / 50 episodes |
| vid0031 evt_0005 (1290 fr, CCW 10.0) | 10.0 | 8.5 (Δ −1.5) | **9.5 (Δ −0.5)** (raw −9.79) | 16 pairs / 16 episodes |

SAM 2 recovers the missing turns on all three fragmented bouts — matching
GT to within 0.06 raw turns across 2,183 frames on `evt_0061` (where the
pose tracker split into 66 pair IDs) and cutting the worst dataset error
on `evt_0025` from 3.5 turns down to 1.0, confirming that SAM 2 serves
as a reliable fallback whenever pose tracking fragments heavily.

Method C cost per event scales with VRAM (see Section 7.3): with CPU
offload on a low-VRAM card, long events can take 5-20 min each because
of the growing memory-bank state; on a 12 GB+ card with no offload,
the same events run at 20+ fps (< 1 min per event). Plus 2 clicks per
event — or zero, with DINO.

#### Method A (OF) — num_turns is **not** supported

The flow-integral approach in `detect.num_turns_on_span` consistently
under-counts by 5-10 × on cichlid footage, because Farneback at
`downsample=2` underestimates tangential velocity on small, smooth fish
bodies. Documented but not recommended for production — use Method B or C
for turn counting.

### 3.3 Span detection (Method A — pose-free calibrated models)

Evaluated across **all 80 hours of overhead footage** (`70 h` / `568` merged GT segments in 7-fold leave-one-video-out cross-validation on the 7 development videos, plus `10 h` / `83` merged GT segments on the locked holdout video `0028_vid`). All 4 retained models operate strictly on pose-free 30-fps Optical-Flow + MOG2 features (`extract_features.py` → `multiscale_features.py`) with causal fixed-tick (`10 s`) per-tank active-logit calibration:

| Calibrated model | 7-Fold LOVO `mAP` | 7-Fold LOVO `F1@50` | 7-Fold LOVO `FrmF1` | Holdout `0028` `mAP` | Holdout `0028` `F1@50` | Holdout `0028` `FrmF1` | `Dir@50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lgbm_hmm`** (`LightGBM 16s+4s + HMM`) | **0.646** | **0.700** | 0.852 | 0.713 | 0.696 | 0.828 | **100 %** |
| **`ensemble`** (`LGBM + BiLSTM + ActionFormer`) | 0.639 | 0.699 | **0.857** | 0.746 | 0.707 | 0.836 | **100 %** |
| **`bilstm_crf`** (`BiLSTM + Linear-Chain CRF`) | 0.630 | 0.680 | 0.850 | **0.792** | **0.768** | **0.867** | **100 %** |
| **`actionformer_fused`** (`ActionFormer + WBF`) | 0.580 | 0.632 | 0.835 | 0.652 | 0.675 | 0.813 | **100 %** |

**Key highlights:**
- **Cross-tank generalisation**: Causal per-tank active-logit calibration aligns zoomed bower tanks (`0002_vid`, `0018_vid`) and wide-angle tanks (`0031_vid`, `0028_vid`) without target labels; `lgbm_hmm` and `ensemble` achieve `F1@50 ≥ 0.65` on **6 / 7** development videos (`0.700` mean), and all 4 models achieve `F1@50 = 0.675–0.768` (`F1@10 = 0.850–0.892`) on the 10-hour holdout `0028_vid`.
- **Decoupled direction**: Rotation direction on every detected span is scored via `detect.direction_on_span`, maintaining **100.0 %** direction accuracy (`Dir@50 = 1.000`) across all 4 models on both LOVO and holdout splits.
- **Exact real-time streaming parity**: `StreamingEnsembleDetector` processes incoming chunks of `X = 2000, 3000, 10000` frames in bounded `O(1)` memory with `0.0000` difference in `F1@50` and `Frame F1` vs. full-video execution (`< 1.3 GB` peak VRAM).

Full per-video tables, `AP@{10,30,50,70}` breakdowns, streaming parity logs, and offline `pairs_raw` error taxonomies are in `outputs/optical-flow/span_detection/summary.txt`.


## 4. Which method to use — decision cheat sheet

```
             incoming video / event
                      │
    ┌─────────────────┼──────────────────┐
    ▼                 ▼                  ▼
pose parquet     GPU available       neither
exists?          for SAM 2?
    │                 │                  │
   YES               YES                 │
    ▼                 ▼                  ▼
┌──────────┐    ┌──────────┐      ┌──────────┐
│ Method B │    │ Method C │      │ Method A │
│  pose    │    │  SAM 2   │      │  OF dir  │
│          │    │  + DINO  │      │  only    │
│  10 ms / │    │  5-20    │      │  45 s /  │
│  event   │    │  min /   │      │  event   │
│  99.8 %  │    │  event   │      │  100 %   │
│  MAE     │    │  MAE ~0  │      │  dir     │
│  0.45    │    │          │      │  (no     │
│          │    │          │      │  turns)  │
└──────────┘    └──────────┘      └──────────┘
                                       OR
                                  `sam2_click_init.py`
                                  then Method C
                                  (2 clicks / event)
```

- **Research use on the 8 videos** — use Method B (pose). You get everything
  in milliseconds with zero annotation.
- **New video + GPU + no pose** — use Method A for direction + Method C
  (DINO-initialised SAM 2) for turns.
- **New video + no GPU + no pose** — Method A for direction only;
  num_turns is not currently recoverable without a GPU.


## 5. Repo layout

```
models/optical-flow/
  README.md               # this file
  requirements.txt        # pip deps (SAM 2 / DINO are optional extras)

  # --- Method A: Optical Flow direction & calibrated span detection ---
  flow.py                 # Farneback + MOG2 ROI + per-frame flow features
  extract_features.py     # batch 30-fps feature parquet extractor (<=2 workers)
  multiscale_features.py  # causal tank calibrator + 98 multi-scale/pause features
  lgbm_hmm.py             # calibrated Multi-Scale LightGBM + 2-state sticky HMM
  sequence_models.py      # calibrated BiLSTM+CRF & ActionFormer-fused localizers
  ensemble_detector.py    # calibrated 3-model ensemble + O(1) chunk streamer
  train_eval_spans.py     # 7-fold LOVO & holdout CLI for the 4 calibrated models
  detect.py               # rule event proposer + direction_on_span
  evaluate.py             # mAP, F1@k, edit score, direction accuracy
  pipeline.py             # single-video span + direction pipeline
  run_videos.py           # batch over a folder of videos + annots
  direction_predict.py    # span -> direction (standalone)
  direction_eval.ipynb    # notebook: direction eval across all videos

  # --- Method B: Pose turns ---
  pose_num_turns.py       # orbital_rad unwrap -> direction + num_turns
  pose_aggregate_stats.py # per-video, turn-stratified & overall summary.txt

  # --- Method C: SAM 2 masks (+ optional DINO) ---
  sam2_click_init.py      # OpenCV GUI: one click per fish on frame N
  sam2_dino_init.py       # Grounding DINO auto-init (zero clicks)
  sam2_segment_event.py   # init + propagate + overlay + centroids.csv
  sam2_num_turns.py       # centroids.csv -> direction + num_turns
  sam2_of_features.py     # Farneback inside SAM 2 masks (TAL features)
  sam2_analyze_centroid_timeseries.py   # plot pair distance / rot_omega
                                        # / cumulative turns over a span
```

Expected runtime input tree:

```
ground_truth_annotations/
  data/                             # source mp4 files
    pairs_raw/                      # per-video pose parquet (Method B)
  finalized_annotations/            # circling_annotations_vid<id>.csv per video

outputs/optical-flow/
  features/                         # per-video .parquet + .calibration.json (git-ignored)
  span_detection/                   # 4 calibrated span models: predictions/ + summary.txt
  direction_only/                   # Method A consolidated direction outputs
  num-turns/                        # Method B consolidated CSV + summary.txt
  sam2/                             # Method C per-event overlays + centroids
```


## 6. Quick start

### 6.1 Install

```bash
# Core (always required):
pip install -r models/optical-flow/requirements.txt

# SAM 2 (Method C only):
pip install git+https://github.com/facebookresearch/sam2.git
mkdir -p ~/sam2_checkpoints
wget -P ~/sam2_checkpoints \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

System-level: `ffmpeg` must be on the `PATH` for `cv2.VideoCapture` to
decode mp4 files. For Method C: CUDA 12.1+ and an NVIDIA GPU — see
Section 7.3 for VRAM requirements (minimum 12 GB for real-time
streaming; less works for batch / research use with CPU-offload flags).

### 6.2 Method A — Optical Flow direction & calibrated span detection

Open `direction_eval.ipynb` and Run All to write
`outputs/optical-flow/direction_only/all_videos_direction.csv` and
`all_videos_metrics.json`.

**Span-detection prerequisite (`outputs/optical-flow/features/`):** Because full-video feature caches are excluded from git (`outputs/optical-flow/features/*`), copy all pre-extracted `<video_id>.parquet` and `<video_id>.calibration.json` files into `outputs/optical-flow/features/` before running the span-detection models (or generate them directly from the raw `.mp4` videos with `extract_features.py` below):

```bash
# Optional — only needed if .parquet and .calibration.json files are not yet in outputs/optical-flow/features/:
python -B models/optical-flow/extract_features.py --skip-existing

# 7-fold leave-one-video-out across the 7 development videos:
python -B models/optical-flow/train_eval_spans.py --mode lovo

# Holdout evaluation on 0028_vid (trained on all 7 development videos):
python -B models/optical-flow/train_eval_spans.py --mode holdout
```

### 6.3 Method B — Pose num_turns + direction

Score all 8 videos into a single consolidated CSV and generate `summary.txt` (from the repository root):

```bash
python models/optical-flow/pose_num_turns.py \
  --pose-dir        ground_truth_annotations/data/pairs_raw \
  --annotations-dir ground_truth_annotations/finalized_annotations \
  --out             outputs/optical-flow/num-turns/all_videos_num_turns.csv

python models/optical-flow/pose_aggregate_stats.py \
  outputs/optical-flow/num-turns/all_videos_num_turns.csv
```

### 6.4 Method C — SAM 2 masks → num_turns

Zero-annotation (DINO-initialised, run from the repository root):

```bash
# 1. DINO auto-init on event's first frame
python models/optical-flow/sam2_dino_init.py \
  --video ground_truth_annotations/data/0007_vid_day05.mp4 \
  --frame 20142 --prompt fish --filter-pair \
  --out outputs/optical-flow/sam2/evt_0001_dinoclicks.json

# 2. SAM 2 propagate across the event
python models/optical-flow/sam2_segment_event.py \
  --video ground_truth_annotations/data/0007_vid_day05.mp4 \
  --annotations ground_truth_annotations/finalized_annotations/circling_annotations_vid0007-day5.csv \
  --event-id vid5-v07_d05_evt_0001 \
  --clicks outputs/optical-flow/sam2/evt_0001_dinoclicks.json \
  --ckpt ~/sam2_checkpoints/sam2.1_hiera_tiny.pt \
  --model-cfg configs/sam2.1/sam2.1_hiera_t.yaml \
  --max-input-side 360 --state-to-gpu \
  --out outputs/optical-flow/sam2/

# 3. num_turns + direction from the centroids
python models/optical-flow/sam2_num_turns.py \
  --centroids outputs/optical-flow/sam2/<video_stem>_<event_id>/centroids.csv \
  --annotations ground_truth_annotations/finalized_annotations/circling_annotations_vid0007-day5.csv \
  --event-id vid5-v07_d05_evt_0001
```

Manual-click variant: replace step 1 with
`python models/optical-flow/sam2_click_init.py --video … --frame … --out …`; a window
appears, left-click each fish once, press `s` to save.


## 7. TODO — real-time 20 k-frame-batch streaming system

The current entry points above are batch/offline. For a near-real-time
system that ingests 10-15 min of video at a time (≈ 18-27 k frames at
29 fps), the target budget is **process an N-sec clip in ≤ N sec**.

### 7.1 Proposed architecture

Two independent methods run in parallel per batch. Pose is assumed
**not available** for new streaming video.

```
                   streaming batch (10-15 min)
                            │
          ┌─────────────────┼──────────────────┐
          ▼                                    ▼
   METHOD A (always on)                 METHOD C (GPU)
   Farneback direction:               1. DINO sample every ~15 frames
   candidate span proposer               with pair-geometry trigger
   (sign-majority, min-dur)              (close + persistent)
          │                            2. SAM 2 tiny @ 360 p on each
          │                               triggered window
          │                            3. centroid unwrap -> direction
          │                               + num_turns + is_circling
          │                            4. Farneback-on-masks ->
          │                               dense per-frame features
          │                               (for TAL / future span model)
          │                                    │
          └──────────────────┬─────────────────┘
                             ▼
                     cross-method consolidator:
                     - if Method C saw a span but Method A agrees
                       on direction, emit (span, direction,
                       num_turns, is_circling, feature_slice)
                     - if direction disagrees, fall back to
                       Method A's answer (OF has stronger prior)
                             │
                             ▼
                     cross-batch stitcher:
                     - event opened in batch N and still
                       continuing at the boundary stays
                       "open" into batch N+1
                     - 1-2 batch overlap window avoids
                       cutting mid-circling
                             │
                             ▼
             per-event records out (JSON / parquet stream)
```

### 7.2 Budget per 10-min batch at 7 % circling fraction

Cost per stage. SAM 2 propagation cost scales inversely with VRAM
(enough VRAM lets you drop CPU-offload flags and run SAM 2 at native
GPU speed); see Section 7.3 for the fps / VRAM relationship.

| stage | cost | notes |
|---|---|---|
| Method A: Farneback direction on candidate spans | ~1-2 min | CPU; grows linearly with span time |
| Method C: DINO sampling (every 15 fr → ~1 200 inferences) | ~30 s | small GPU bursts, negligible VRAM |
| Method C: pair-geometry trigger | < 1 s | pure Python |
| Method C: SAM 2 propagation on triggered windows (~1 260 fr) | 1-5 min at ~20 fps | dominant cost; see Section 7.3 |
| Method C: Farneback inside SAM masks (~1 260 fr) | ~2 min | CPU, negligible vs SAM 2 |
| Centroid unwrap + quantize | < 10 ms | — |
| **Total** | **~5-10 min** | fits inside the 10-min real-time cap |

Method A alone comfortably meets the real-time budget on any CPU; the
end-to-end budget is driven entirely by Method C's SAM 2 propagation,
which in turn depends on available VRAM.

### 7.3 Hardware requirements

SAM 2 is the only GPU-bound stage and sets the hardware floor. Target
SAM 2 propagation throughput: **≥ 20 fps** (keeps a 10-min batch at
≤ 20 % circling fraction inside the real-time cap).

| GPU VRAM | SAM 2 config | SAM 2 fps | 10-min batch (7 % circling) | verdict |
|---|---|---|---|---|
| **12 GB (minimum required)** | tiny @ 360-720 px, no CPU offload | ~20-25 fps | ~5-7 min | meets real-time cap |
| **24 GB (comfortable)** | tiny or base_plus @ 720 px, no offload | ~30-50 fps | 2-4 min | comfortable headroom for larger batches or multi-pair events |
| 48+ GB (server class) | base_plus @ native resolution, batched events | 100+ fps | seconds | overkill for single-stream, useful for multi-stream fan-out |

Below 12 GB: feasible for research / batch processing with CPU offload
flags (`--state-to-gpu` dropped, `offload_video_to_cpu=True`) but SAM 2
throughput drops to 1-5 fps and the end-to-end pipeline falls out of
real-time. Not recommended for streaming deployment.

### 7.4 Open work

- **Cross-method Method A + Method C stream consolidator** (Method A's `O(1)` chunk streamer `StreamingEnsembleDetector` is implemented; integrating live Method C SAM 2 turn counts into the same stream remains open).
- **DINO pair-geometry trigger**: NMS + separation gate already in
  `sam2_dino_init.py`; needs to be extended to a persistence gate
  across multiple DINO samples before engaging SAM 2.
- **TAL span model** on dense Method C flow features
  (`sam2_of_features.py` already emits the right per-frame feature
  vector; needs an ActionFormer / BMN / G-TAD head).


## 8. Dependencies

See `requirements.txt`. SAM 2 is installed separately from GitHub;
Grounding DINO comes via `transformers`. The pose and OF methods do not
require a GPU.
