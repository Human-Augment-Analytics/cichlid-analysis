"""Run the registered leave-one-video-out models and the final seeded holdout on Modal."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = 'cichlid-rl-runs'
image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libgomp1')
    .pip_install(
        'torch==2.15.0', 'numpy==2.4.6', 'polars==2.2.0', 'scipy==1.17.1',
        'pandas==3.1.1', 'scikit-learn==1.9.1', 'pyarrow==26.0.1',
        'xgboost>=3.2,<4', 'matplotlib', 'marimo', 'pyyaml', 'tqdm', 'rich',
        'dill', 'joblib', 'psutil', 'markdown', 'numexpr', 'tables', 'opencv-python-headless',
        'altair', 'python-dotenv',
    )
    .workdir('/code')
    .add_local_dir(ROOT / 'evaluation', '/code/evaluation')
    .add_local_dir(ROOT / 'models', '/code/models')
    .add_local_dir(ROOT / 'feature_engineering', '/code/feature_engineering')
    .add_local_dir(ROOT / 'ground_truth_annotations', '/code/ground_truth_annotations')
)
app = modal.App('cichlid-generalizability', image=image)
volume = modal.Volume.from_name(VOLUME_NAME)
resources = dict(cpu=8, memory=49152, timeout=8 * 3600, volumes={'/artifacts': volume})


def collect(folder):
    files = [folder / name for name in ('fold.json', 'video_frames.json', 'run.log', 'errors.json')]
    files.extend((folder / 'predictions').glob('*/*.csv'))
    files.extend(path for pattern in ('*/training_curve.csv', '*/training_curve.png', '*/model.joblib')
                 for path in folder.glob(pattern))  # model.joblib: re-predict later without retraining
    return {str(path.relative_to(folder)): path.read_bytes() for path in files if path.is_file()}


def run_models(video, names, final, batch, lane, work, use_reviewed_negatives):
    import sys
    sys.path.insert(0, '/code')
    os.environ.update(OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8',
                      POLARS_MAX_THREADS='8', MPLBACKEND='Agg')
    from evaluation.generalizability import run_fold, split_videos

    holdout, cv = split_videos()
    phase = 'holdout' if final else 'folds'
    folder = work / video
    dest = Path('/artifacts/generalizability') / batch / phase / lane / video
    errors = {}
    for name in names:
        offset = (folder / 'run.log').stat().st_size if (folder / 'run.log').exists() else 0
        try:
            run_fold(video, cv, [name], '/artifacts/generalizability-inputs', holdout=holdout,
                     folds_dir=work, final=final, use_reviewed_negatives=use_reviewed_negatives)
        except (RuntimeError, SystemExit) as error:
            errors[name] = str(error)
            print(f'{video} {name}: {error}', flush=True)
            if (folder / 'run.log').exists():
                with (folder / 'run.log').open('rb') as log:
                    log.seek(offset)
                    print(log.read()[-4500:].decode(errors='replace'), flush=True)
        (folder / 'errors.json').write_text(json.dumps(errors, indent=2))
        for relative, data in collect(folder).items():
            path = dest / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        volume.commit()
    return collect(folder)


@app.function(**resources)
def cpu_models(video, names, final, batch, lane, use_reviewed_negatives):
    with TemporaryDirectory(prefix='cichlid-evaluation-') as work:
        return run_models(video, names, final, batch, lane, Path(work), use_reviewed_negatives)


@app.function(gpu='L40S', **resources)
def gpu_models(video, names, final, batch, lane, use_reviewed_negatives):
    os.environ['RL_DEVICE'] = 'cuda'
    with TemporaryDirectory(prefix='cichlid-evaluation-') as work:
        return run_models(video, names, final, batch, lane, Path(work), use_reviewed_negatives)


@app.function(timeout=20 * 3600)
def run_batch(batch, stages, lanes, use_reviewed_negatives):
    results = {}
    for stage, videos in stages:
        final = stage == 'holdout'
        calls = [
            (video, lane, (gpu_models if use_gpu else cpu_models).spawn(video, names, final, batch, lane, use_reviewed_negatives))
            for video in videos
            for lane, (use_gpu, names) in lanes.items()
        ]
        print(f'{batch} {stage}: submitted {len(calls)} tasks', flush=True)
        for video, lane, call in calls:
            try:
                files = call.get()
                errors = json.loads(files['errors.json'])
            except Exception as error:
                print(f'{video} {lane}: {error!r}', flush=True)
                errors = {'worker': repr(error)}
                files = {}
            print(f'{video} {lane}: {errors or "complete"}', flush=True)
            results[f'{stage}/{lane}/{video}'] = (files, errors)
    return results


@app.local_entrypoint()
def main(batch: str = '', models: str = 'rl_fqi_turns', phase: str = 'all', test: str = '',
         without_reviewed_negatives: bool = False):
    from evaluation.generalizability import GENERALIZABILITY_DIR, LIVE_EXPERIMENTS, MODELS, split_videos

    batch = batch or datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    holdout, cv = split_videos()
    if phase not in ('all', 'folds', 'holdout'):
        raise ValueError(f'Unknown phase {phase}')
    if test and (phase != 'folds' or test not in cv):
        raise ValueError('--test requires --phase folds and a cross-validation video')
    # Decode-only models ('uses') after the model they decode, in its lane (they read its fold predictions).
    selected = sorted(set(models.split(',')), key=lambda name: (bool(MODELS[name].get('uses')), name))
    for name in selected:
        dependency = MODELS[name].get('uses')
        if dependency and dependency not in selected:
            raise ValueError(f'{name} requires {dependency}')
    lanes, lane_of = {}, {}
    for name in selected:
        dependency = MODELS[name].get('uses')
        if dependency in lane_of and name.startswith('rl_'):
            lane_of[name] = lane_of[dependency]
            lanes[lane_of[name]][1].append(name)
            continue
        use_gpu = name.startswith(('rl_ppo_', 'rl_ddpg_', 'rl_dt_', 'rl_nfqi_', 'actionformer_'))
        if use_gpu:
            lane = name.split('_')[1] if name.startswith('rl_') else 'actionformer'
        else:
            lane = 'fqi' if name.startswith('rl_fqi_') else 'frame'
        if name in LIVE_EXPERIMENTS or name == 'rl_dt_turns_live_swap':
            lane = name
        if phase == 'holdout' and not name.startswith('rl_'):
            lane = MODELS[name].get('uses', name)
        lanes.setdefault(lane, (use_gpu, []))[1].append(name)
        lane_of[name] = lane
    stages = [(stage, videos) for stage, videos in (('folds', [test] if test else cv), ('holdout', [holdout]))
              if phase in ('all', stage)]
    destination = GENERALIZABILITY_DIR / 'modal' / batch
    call = run_batch.spawn(batch, stages, lanes, not without_reviewed_negatives)
    print(f'{batch}: {call.object_id}', flush=True)
    did_fail = False
    for relative_folder, (files, errors) in call.get().items():
        for relative, data in files.items():
            path = destination / relative_folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f'{relative_folder}: {errors or "complete"}', flush=True)
        did_fail |= bool(errors)
    if did_fail:
        raise SystemExit('Some model runs failed. See errors.json and run.log.')
