"""One proxy benchmark run or one LOVO fold of the live DT, from cached step observations (no pose data).

Runs inside a Modal container (modal_app.py) or locally for a smoke test:

    python worker.py bench --code CODE --data DATA --spec SPEC.json --seed 1 --work /tmp/w --out RESULT_DIR
    python worker.py fold  --code CODE --data DATA --test 0007_vid --work /tmp/w --out RESULT_DIR [--updates 20]

DATA (outputs/rl_selection/augtune/modal/data): steps/ (pairturnslive step observations of the 7 fold videos; their
signature lists no pose inputs), proxy/ (spans, frame counts and video meta of the proxy), folds/<test video>/ (frame
counts and video meta of each fold's training and test sets).
bench: the rules of outputs/rl_selection/codex_loop/bench.py (copy: bench_modal.py), fold-1 OOF of 6 videos, F1@50.
fold: evaluation.generalizability.run_fold for MODEL with the 'pair' preparation marked done, so only the train and
predict commands run. OUT gets fold.json, run.log, video_frames.json and predictions/MODEL/<test>.csv.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = shutil.ignore_patterns('outputs', '.git', '__pycache__', '.venv', '.claude')
MODEL = 'rl_dt_turns_live_swap'


def bench(args):
    work = Path(args.work)
    cache = work / 'cache'
    shutil.copytree(Path(args.data) / 'proxy', cache, dirs_exist_ok=True)
    shutil.copytree(Path(args.data) / 'steps', cache / 'rl_fqi_steps', dirs_exist_ok=True)
    code = work / 'code'
    shutil.copytree(args.code, code, dirs_exist_ok=True, ignore=SKIP)
    spec = json.loads(Path(args.spec).read_text())
    name = f'{spec["name"]}{"_seed" + str(args.seed) if args.seed else ""}'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'BENCH_ROOT': str(work), 'BENCH_THREADS': os.environ.get('BENCH_THREADS', '8')}
    with open(out / f'{name}.log', 'w') as log:
        status = subprocess.run([sys.executable, str(HERE / 'bench_modal.py'), '--code', str(code), '--spec', args.spec,
                                 '--out', str(out / f'{name}.json'), '--seed-offset', str(args.seed)],
                                cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'bench {name}: exit {status}', flush=True)
    return status


def fold(args):
    work = Path(args.work)
    code = work / 'code'
    shutil.copytree(args.code, code, dirs_exist_ok=True, ignore=SKIP)
    folds = work / 'folds'
    folder = folds / args.test
    shutil.copytree(Path(args.data) / 'folds' / args.test, folder, dirs_exist_ok=True)
    shutil.copytree(Path(args.data) / 'steps', folder / 'rl_fqi_steps', dirs_exist_ok=True)
    no_data = work / 'no_pose_data'
    no_data.mkdir(parents=True, exist_ok=True)
    os.chdir(code)
    sys.path.insert(0, str(code))
    import evaluation.generalizability as g

    holdout, cv = g.split_videos()
    train = sorted(v for v in cv if v != args.test)
    # The step observations are cached, so the pose preparation ('pair') is not needed.
    (folder / 'fold.json').write_text(json.dumps({'test_video': args.test, 'train_videos': train, 'seed': g.SEED,
                                                  'prepared': ['pair'], 'models': {}}, indent=2) + '\n')
    if args.updates:  # smoke test: a tiny training budget
        spec = g.MODELS[MODEL]
        spec['train'] = spec['train'][:-2] + ['--updates', str(args.updates), '--batch', '8', '--context-steps', '16',
                                              *spec['train'][-2:]]
    error = None
    try:
        g.run_fold(args.test, cv, [MODEL], no_data, None, holdout, folds)
    except Exception as exc:  # noqa: BLE001 - keep the log and report the failure
        error = repr(exc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in ('fold.json', 'run.log', 'video_frames.json', 'finalized_spans.csv'):
        if (folder / item).exists():
            shutil.copy2(folder / item, out / item)
    predictions = folder / 'predictions' / MODEL
    if predictions.exists():
        shutil.copytree(predictions, out / 'predictions' / MODEL, dirs_exist_ok=True)
    print(f'fold {args.test}: {"error " + error if error else "done"}', flush=True)
    return 1 if error else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=['bench', 'fold'])
    parser.add_argument('--code', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--spec')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--test')
    parser.add_argument('--updates', type=int, default=0)
    a = parser.parse_args()
    sys.exit(bench(a) if a.what == 'bench' else fold(a))
