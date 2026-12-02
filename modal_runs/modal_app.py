"""Remaining live-DT runs on Modal GPUs: the rest of augtune stage 4 (proxy) and the 7 LOVO folds of the untuned setting.

    modal run modal_runs/modal_app.py::smoke                       # CUDA check + one fold, tiny budget
    modal run --detach modal_runs/modal_app.py::main --what stage4   # hp06 seed 2, hp01 seeds 1 and 2 (in parallel)
    modal run --detach modal_runs/modal_app.py::main --what folds    # the 7 folds of rl_dt_turns_live_swap (parallel)
    modal run --detach modal_runs/modal_app.py::main --what all

Inputs come only from cached step observations (outputs/rl_selection/augtune/modal/data); no pose data is uploaded.
Code: the proxy runs use the codex-loop worktree (branch augtune, as the augtune driver did); the folds use branch
reward-overlap (it registers rl_dt_turns_live_swap; its new options are off by default).
Every run also writes its files to the Modal volume `cichlid-rl-runs` (fetch with `modal volume get` if this local
client stops); the local entrypoint writes them to:
- stage 4: outputs/rl_selection/augtune/results/<spec>_seed<k>.json/.log (the driver's names);
- folds: outputs/generalizability/modal_swap/folds/<test video>/ (fold.json, run.log, predictions/...).
"""
import json
import subprocess
from pathlib import Path

import modal

MAIN = Path('/Users/ding/omscs-rs/cichlid-analysis')
HERE = Path(__file__).resolve().parent
AUGTUNE = MAIN / 'outputs' / 'rl_selection' / 'augtune'
DATA = AUGTUNE / 'modal' / 'data'
FOLDS_OUT = MAIN / 'outputs' / 'generalizability' / 'modal_swap' / 'folds'
STAGE4 = [('hp06', 2), ('hp01', 1), ('hp01', 2)]
FOLDS = ['0007_vid', '0031_vid', '0037_vid', 'vid3-v13_d13', 'vid5-v07_d05', 'vid6-v18_d18', 'vid7-v02_d00']
SKIP = ['outputs', '.git', '**/__pycache__', '.venv', '.claude', 'eda', 'visualization', 'tests']
GPU = 'L40S'

image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.15.0', 'numpy==2.4.6', 'polars==2.2.0', 'scipy==1.17.1', 'pandas==3.1.1',
                      'scikit-learn==1.9.1', 'pyarrow==26.0.1', 'matplotlib', 'marimo', 'pyyaml', 'tqdm', 'rich',
                      'dill', 'joblib', 'psutil', 'markdown', 'numexpr')
         .add_local_dir('/Users/ding/omscs-rs/cichlid-analysis-codex-loop', '/code/augtune', ignore=SKIP)
         .add_local_dir('/Users/ding/omscs-rs/cichlid-analysis-reward', '/code/reward', ignore=SKIP)
         .add_local_dir(str(DATA), '/data')
         .add_local_file(str(HERE / 'worker.py'), '/worker/worker.py')
         .add_local_file(str(HERE / 'bench_modal.py'), '/worker/bench_modal.py'))
app = modal.App('cichlid-rl-dt', image=image)
volume = modal.Volume.from_name('cichlid-rl-runs', create_if_missing=True)
ENV = {'RL_DEVICE': 'cuda', 'BENCH_THREADS': '8', 'PYTHONUNBUFFERED': '1',
       'BENCH_COMMIT': '66361ba71cc78a73707da06562dc358df6bedc52'}  # codex-loop worktree (branch augtune), uploaded as is


def collect(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in Path(folder).rglob('*') if p.is_file()}


def worker(args, out):
    import os
    result = subprocess.run(['python', '/worker/worker.py', *args, '--out', out], env={**os.environ, **ENV})
    volume.commit()
    return result.returncode


@app.function(gpu=GPU, timeout=600)
def check():
    import torch
    x = torch.ones(256, 256, device='cuda')
    return f'torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}, ok {float((x @ x).sum())}'


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=6 * 3600, volumes={'/results': volume})
def bench(spec: dict, seed: int) -> dict:
    name = f'{spec["name"]}{"_seed" + str(seed) if seed else ""}'
    Path('/tmp/spec.json').write_text(json.dumps(spec))
    out = f'/results/stage4/{name}'
    code = worker(['bench', '--code', '/code/augtune', '--data', '/data', '--spec', '/tmp/spec.json', '--seed', str(seed),
                   '--work', '/tmp/work'], out)
    return {'exit': code, 'files': collect(out)}


@app.function(gpu=GPU, cpu=8.0, memory=32768, timeout=8 * 3600, volumes={'/results': volume})
def fold(test: str, updates: int = 0) -> dict:
    out = f'/results/{"smoke" if updates else "folds"}/{test}'
    code = worker(['fold', '--code', '/code/reward', '--data', '/data', '--test', test, '--work', '/tmp/work',
                   '--updates', str(updates)], out)
    return {'exit': code, 'files': collect(out)}


@app.local_entrypoint()
def smoke():
    """CUDA check and one fold with a tiny training budget (about 5 min)."""
    print(check.remote(), flush=True)
    result = fold.remote('0031_vid', updates=20)
    log = result['files'].get('run.log', b'').decode()[-1500:]
    print(f'smoke fold exit {result["exit"]}, files {sorted(result["files"])}\n{log}', flush=True)


def write(files, dest):
    for rel, data in files.items():
        path = Path(dest) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


@app.local_entrypoint()
def main(what: str = 'all', runs: str = ''):
    """``--runs hp06:1,hp01:2`` runs those proxy benches (spec name:seed) instead of the STAGE4 list."""
    handles = []
    stage4 = [(r.split(':')[0], int(r.split(':')[1])) for r in runs.split(',') if r] or STAGE4
    if what in ('stage4', 'all'):
        for name, seed in stage4:
            spec = json.loads((AUGTUNE / 'specs' / f'{name}.json').read_text())
            handles.append(('bench', f'{name}_seed{seed}', bench.spawn(spec, seed)))
    if what in ('folds', 'all'):
        handles += [('fold', test, fold.spawn(test)) for test in FOLDS]
    print(f'spawned {len(handles)} runs: {[h[1] for h in handles]}', flush=True)
    for kind, name, handle in handles:
        try:
            result = handle.get()
        except Exception as error:  # noqa: BLE001
            print(f'{kind} {name}: FAILED ({error!r}); files may be on the volume', flush=True)
            continue
        write(result['files'], AUGTUNE / 'results' if kind == 'bench' else FOLDS_OUT / name)
        print(f'{kind} {name}: exit {result["exit"]}, {len(result["files"])} files written', flush=True)
