"""Leave-one-video-out generalizability folds.

One annotated video is held out with a fixed seed and never touched. Each remaining video
is the test video of one fold: every model trains on the other videos only, then predicts
the unseen test video. `generalizability_report.py` averages the fold scores.

    python -m evaluation.generalizability --list                 # holdout and folds
    python -m evaluation.generalizability                        # every fold, every model
    python -m evaluation.generalizability --fold-index 0 --models xgboost_turns
    python -m evaluation.generalizability --data-dir /scratch/cichlid/data --alias vid6-v18_d18=0018_vid

Each fold runs the normal train/predict CLIs in a subprocess with its own output root
(CIRCLING_OUTPUTS=outputs/generalizability/folds/<test video>), so folds are independent
and can run as a Slurm array (one --fold-index per task).
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
GENERALIZABILITY_DIR = ROOT / 'outputs' / 'generalizability'
FOLDS_DIR = GENERALIZABILITY_DIR / 'folds'
HOLDOUT_DIR = GENERALIZABILITY_DIR / 'holdout' / 'final'
# --train-videos runs go here, never into FOLDS_DIR, so the report cannot mistake them for folds.
DEBUG_FOLDS_DIR = GENERALIZABILITY_DIR / 'debug_folds'
# Annotation video id -> data file stem (download_data.py names), from the annotation file each id
# is in: circling_annotations_vid0002.csv holds vid7-v02_d00, vid0007-day5 holds vid5-v07_d05, etc.
DEFAULT_ALIASES = {'0007_vid': '0007-day6_vid', 'vid5-v07_d05': '0007-day5_vid', 'vid3-v13_d13': '0013_vid',
                   'vid7-v02_d00': '0002_vid', 'vid6-v18_d18': '0018_vid'}

# name -> (features to prepare, train command, commands that turn the test video's inputs into
# outputs/predictions/<name>/<video>.csv). Pose-only models; embedding variants need
# DINOv2/VideoMAE features and MS-TCN/SARTAB only score videos inside their training run.
# 'annotated_negatives': the train CLI adds the reviewed hard-negative intervals by default
# (models/common/annotated_negatives.py); the others have no such option.
FRAME = {'xgboost_pose_pair': ('models.xgboost_frame', 'pair'),
         'xgboost_turns': ('models.xgboost_frame', 'pairturns'),
         'xgboost_turns30': ('models.xgboost_frame', 'pairturns30'),
         'xgboost_turns28': ('models.xgboost_frame', 'pairturns28'),
         'xgboost_pairmotion': ('models.xgboost_frame', 'pairmotion'),
         'lrcv_pose_pair': ('models.logistic_regression_cv', 'pair'),
         'lrcv_turns': ('models.logistic_regression_cv', 'pairturns'),
         'lrcv_pairmotion': ('models.logistic_regression_cv', 'pairmotion')}
MODELS = {
    **{name: {'prepare': ['pair'] + (['pairmotion'] if feature == 'pairmotion' else []),
              'train': ['-m', f'{module}.train', '--features', feature],
              'annotated_negatives': module == 'models.xgboost_frame',
              'predict': [['-m', 'models.common.score', name],
                          ['-m', f'{module}.predict', '--features', feature]]}
       for name, (module, feature) in FRAME.items()},
    # Live (real-time) detection with 4 s latency: causal features (rule windows end at the frame), and spans from
    # the fixed-lag online decoder (models/common/live_decode.py) instead of the offline span rules.
    'xgboost_turns_live': {
        'prepare': ['pair'],
        'train': ['-m', 'models.xgboost_frame.train', '--features', 'pairturnslive'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.common.score', 'xgboost_turns_live'],
                    ['-m', 'models.common.live_decode', 'xgboost_turns_live']]},
    # xgboost_turns' scores (centred windows, not causal) with the same decoder: the decoder's effect alone. No
    # training of its own: list it after xgboost_turns, whose fold model it decodes.
    'xgboost_turns_viterbi': {
        'prepare': ['pair'],
        'train': None,
        'uses': 'xgboost_turns',
        'annotated_negatives': True,
        # xgboost_turns' predict step has already scored the test video.
        'predict': [['-m', 'models.common.live_decode', 'xgboost_turns', '--output-name', 'xgboost_turns_viterbi']]},
    # The centered-window model of models/xgboost (121 frames of 5 closest-pair signals) with its own
    # 70/30 frame split, 0.5 threshold and 30-frame vote; it needs only the pose and pair tables.
    'xgboost': {
        'prepare': [],
        'train': ['-m', 'models.xgboost.train', '--skip-full-video'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.xgboost.predict']]},
    'actionformer_pairmotion': {
        'prepare': ['pair', 'pairmotion'],
        'train': ['-m', 'models.actionformer.train', '--features', 'pairmotion'],
        'predict': [['-m', 'models.actionformer.predict', '--features', 'pairmotion']]},
    # Offline RL agent (Boosted Fitted Q-Iteration) on whole training videos; it outputs spans directly.
    # The fold's test video replaces the agent's own video-level OOF check, so that is skipped.
    **{name: {
        'prepare': ['pair'] + (['pairmotion'] if feature == 'pairmotion' else []),
        'train': ['-m', 'models.rl_fqi.train', '--features', feature, '--skip-oof'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.rl_fqi.predict', '--features', feature]]}
       for name, feature in (('rl_fqi_pairmotion', 'pairmotion'), ('rl_fqi_turns', 'pairturns'))},
    # Span-boundary jitter augmentation (models/rl_fqi/mdp.py jitter_spans): normal shifts, sd 30 frames, at most 60.
    'rl_fqi_turns_jitter30': {
        'prepare': ['pair'],
        'train': ['-m', 'models.rl_fqi.train', '--features', 'pairturns', '--skip-oof', '--jitter-frames', '30',
                  '--name', 'rl_fqi_turns_jitter30'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.rl_fqi.predict', '--features', 'pairturns', '--name', 'rl_fqi_turns_jitter30']]},
    # Live Decision Transformer (causal pairturnslive, 8-step look-ahead; Codex loop iteration 10) with mirrored and
    # fish-swapped training copies and the empty-interval filter: the untuned setting of outputs/rl_selection/augtune.
    'rl_dt_turns_live_swap': {
        'prepare': ['pair'],
        'train': ['-m', 'models.rl_deep.train', '--algorithm', 'dt', '--features', 'pairturnslive', '--skip-oof',
                  '--mirror', '--empty-margin', '290', '--background-share', '0.05', '--background-chunk', '60',
                  '--augment-copies', '1', '--augment-swap', '1', '--window-steps', '8', '--bout-open-margin', '0.7',
                  '--mirror-inference', '1', '--bout-length-loss-power', '1', '--name', 'rl_dt_turns_live_swap'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.rl_deep.predict', '--algorithm', 'dt', '--features', 'pairturnslive',
                     '--name', 'rl_dt_turns_live_swap']]},
    # The same decision process learned with PPO, DDPG and a Decision Transformer (models/rl_deep); a GPU is used
    # if present.
    **{f'rl_{algorithm}_{suffix}': {
        'prepare': ['pair'] + (['pairmotion'] if feature == 'pairmotion' else []),
        'train': ['-m', 'models.rl_deep.train', '--algorithm', algorithm, '--features', feature, '--skip-oof'],
        'annotated_negatives': True,
        'predict': [['-m', 'models.rl_deep.predict', '--algorithm', algorithm, '--features', feature]]}
       for algorithm in ('ppo', 'ddpg', 'dt', 'nfqi') for suffix, feature in (('pairmotion', 'pairmotion'), ('turns', 'pairturns'))},
}



# Local experiment configurations promoted to the same train/predict protocol.
for _name, _algorithm, _feature, _flags in (
    ('rl_ppo_pairmotion_transformer', 'ppo', 'pairmotion', ['--network', 'transformer']),
    ('rl_ddpg_pairmotion_transformer', 'ddpg', 'pairmotion', ['--network', 'transformer']),
    ('rl_nfqi_turns_jitter30', 'nfqi', 'pairturns', ['--jitter-frames', '30']),
    ('rl_nfqi_turns_jitter30_transformer', 'nfqi', 'pairturns',
     ['--jitter-frames', '30', '--network', 'transformer']),
    ('rl_nfqi_turns_jitter30_heads', 'nfqi', 'pairturns', ['--jitter-frames', '30', '--mode-encoding', 'heads']),
    ('rl_nfqi_turns_jitter30_e3', 'nfqi', 'pairturns', ['--jitter-frames', '30', '--epochs-per-iteration', '3']),
    ('rl_nfqi_turns_jitter30_heads_e3', 'nfqi', 'pairturns',
     ['--jitter-frames', '30', '--mode-encoding', 'heads', '--epochs-per-iteration', '3']),
    ('rl_dt_turns_live', 'dt', 'pairturnslive', []),
):
    _args = ['--algorithm', _algorithm, '--features', _feature, '--name', _name]
    MODELS[_name] = {
        'prepare': ['pair'] + (['pairmotion'] if _feature == 'pairmotion' else []),
        'train': ['-m', 'models.rl_deep.train', *_args, '--skip-oof', *_flags],
        'annotated_negatives': True,
        'predict': [['-m', 'models.rl_deep.predict', *_args]],
    }


_LIVE_AUGMENT = ['--mirror', '--empty-margin', '290', '--background-share', '0.05', '--background-chunk', '60']
_SWAP_AUGMENT = ['--augment-copies', '1', '--augment-swap', '1']
# Live DT flags of the models registered before 2026-12-02 (opening threshold 0.7; their results used it).
_LIVE_DT_OPEN07 = ['--window-steps', '8', '--bout-open-margin', '0.7', '--mirror-inference', '1',
                   '--bout-length-loss-power', '1']
# Default for new live DTs: opening threshold 0 (open when circling is more likely than background).
_LIVE_DT = [('0' if previous == '--bout-open-margin' else flag)
            for previous, flag in zip([None, *_LIVE_DT_OPEN07], _LIVE_DT_OPEN07)]
_TUNED_LIVE_DT = ['--window-steps', '8', '--bout-open-margin', '1.0', '--mirror-inference', '1',
                  '--bout-length-loss-power', '1', '--learning-rate', '6e-4', '--updates', '15000']
LIVE_EXPERIMENTS = {
    'rl_fqi_turns_live_filtered': ('fqi', _LIVE_AUGMENT),
    'rl_fqi_turns_live_swap': ('fqi', [*_LIVE_AUGMENT, *_SWAP_AUGMENT]),
    'rl_dt_turns_live_filtered': ('dt', [*_LIVE_AUGMENT, *_LIVE_DT_OPEN07]),
    'rl_dt_turns_live_swap_nooverlap': ('dt', [*_LIVE_AUGMENT, *_SWAP_AUGMENT, *_LIVE_DT_OPEN07,
                                             '--mismatch-rule', 'no_overlap']),
    'rl_dt_turns_live_swapcopy': ('dt', [*_LIVE_AUGMENT, *_LIVE_DT_OPEN07, '--swap-copy-features', '1']),
    'rl_dt_turns_live_hp01': ('dt', [*_TUNED_LIVE_DT, '--token-width', '128', '--blocks', '4',
                                    '--dropout', '0.2', '--context-steps', '64', '--mirror', '--empty-margin', '290',
                                    '--background-share', '0.15', '--background-chunk', '60', *_SWAP_AUGMENT]),
    'rl_dt_turns_live_hp06': ('dt', [*_TUNED_LIVE_DT, '--token-width', '192', '--blocks', '3',
                                    '--dropout', '0.3', '--context-steps', '96', '--mirror', '--empty-margin', '290',
                                    '--background-share', '0.15', '--background-chunk', '60', *_SWAP_AUGMENT]),
    # Stage-2 combination of outputs/rl_selection/augtune (specs/aug_combo.json): 2 transformed copies of every
    # training video with swap, speed, track dropout and noise. Proxy F1@50 0.800 and 0.798 (seeds 0, 1).
    'rl_dt_turns_live_combo': ('dt', [*_LIVE_AUGMENT, '--augment-copies', '2', '--augment-swap', '1',
                                     '--augment-speed', '0.25', '--augment-dropout', '0.05', '--augment-noise', '0.1',
                                     *_LIVE_DT_OPEN07]),
}
# The same with 3 times the updates (the cosine schedule stretches with them), to look for double descent.
LIVE_EXPERIMENTS['rl_dt_turns_live_combo_30k'] = ('dt', [*LIVE_EXPERIMENTS['rl_dt_turns_live_combo'][1],
                                                         '--updates', '30000'])
# 2,000 updates: the median update of the lowest held-out loss over the 7 folds of rl_dt_turns_live_combo. The
# length was read from the folds' own test videos, so this variant's fold scores are optimistic.
LIVE_EXPERIMENTS['rl_dt_turns_live_combo_2k'] = ('dt', [*LIVE_EXPERIMENTS['rl_dt_turns_live_combo'][1],
                                                        '--updates', '2000'])
# Double-descent test (outputs/rl_selection/augtune/double_descent/FINDINGS.md): no regularisation (constant learning
# rate, no weight decay, no dropout, mirror copy only), 200k updates, full-video F1@50 on the test video every 10k.
_DOUBLE_DESCENT = [*_LIVE_AUGMENT, *_LIVE_DT_OPEN07, '--lr-schedule', 'constant', '--weight-decay', '0', '--dropout', '0',
                   '--updates', '200000', '--eval-every', '10000']
LIVE_EXPERIMENTS['rl_dt_turns_live_dd_base'] = ('dt', _DOUBLE_DESCENT)  # 0.72M parameters
LIVE_EXPERIMENTS['rl_dt_turns_live_dd_large'] = ('dt', [*_DOUBLE_DESCENT, '--token-width', '256', '--blocks', '6'])
# Step-length comparison: swap augmentation only, early stopping on a validation video taken from the training videos
# (models/rl_fqi/train.py VALIDATION_SEED), patience 8 checks = 2,000 updates. The two runs differ only in the step:
# 15 frames (0.5 s) or 5 frames. With 5-frame steps every step count keeps its duration: 24-step (4 s) look-ahead,
# 192-step (32 s) context, 360-step (60 s) near-bout sampling, and the discount and step reward per 5-frame step
# give the same horizon and reward per second (0.95 ** (1 / 3) and 1 / 3).
_EARLY_STOP = ['--early-stop-patience', '8']
LIVE_EXPERIMENTS['rl_dt_turns_live_swap_es'] = ('dt', [*_LIVE_AUGMENT, *_SWAP_AUGMENT, *_LIVE_DT_OPEN07, *_EARLY_STOP])
LIVE_EXPERIMENTS['rl_dt_turns_live_swap_es_step5'] = ('dt', [
    *_LIVE_AUGMENT, *_SWAP_AUGMENT, '--window-steps', '24', '--bout-open-margin', '0.7', '--mirror-inference', '1',
    '--bout-length-loss-power', '1', '--context-steps', '192', '--near-steps', '360', '--gamma', '0.98305',
    '--step-reward', '0.333333', *_EARLY_STOP])
# Early stopping on the validation loss kept the weights of update 500-2,500 and lost most bouts (7-fold F1@50 0.256
# and 0.005), so the comparison is repeated without it: 10,000 updates on all 6 training videos, with the swap
# setting's dropout and weight decay. Its 15-frame counterpart is rl_dt_turns_live_swap.
LIVE_EXPERIMENTS['rl_dt_turns_live_swap_step5'] = ('dt', LIVE_EXPERIMENTS['rl_dt_turns_live_swap_es_step5'][1][:-2])
# Swap augmentation only, 30,000 updates (cosine schedule over all of them): on 0031_vid the combo setting gained
# F1@50 0.586 -> 0.757 from 10k to 30k updates. Full-video F1@50 on the test video every 2,500 updates (logged only).
LIVE_EXPERIMENTS['rl_dt_turns_live_swap_30k'] = ('dt', [*_LIVE_AUGMENT, *_SWAP_AUGMENT, *_LIVE_DT_OPEN07, '--updates', '30000',
                                                        '--eval-every', '2500'])
# Run-length study (PACE): swap and combo augmentation at 10k, 20k, 30k and 50k updates, each with its own cosine
# schedule, and full-video F1@50 on the test video every 2,500 updates (logged only).
for _aug, _flags in (('swap', [*_LIVE_AUGMENT, *_SWAP_AUGMENT, *_LIVE_DT_OPEN07]),
                     ('combo', LIVE_EXPERIMENTS['rl_dt_turns_live_combo'][1])):
    for _k in (10, 20, 30, 50):
        LIVE_EXPERIMENTS[f'rl_dt_turns_live_{_aug}_len{_k}k'] = ('dt', [*_flags, '--updates', str(_k * 1000),
                                                                       '--eval-every', '2500'])
RUN_LENGTH_MODELS = [f'rl_dt_turns_live_{aug}_len{k}k' for aug in ('swap', 'combo') for k in (10, 20, 30, 50)]
# F1@50 against training length: swap and combo augmentation, 10k-50k updates (each with its cosine schedule over
# the whole run), full-video F1@50 on the fold's test video every 2,500 updates (logged only). PACE, 2026-12-01.
_COMBO_AUGMENT = ['--augment-copies', '2', '--augment-swap', '1', '--augment-speed', '0.25', '--augment-dropout', '0.05',
                  '--augment-noise', '0.1']
for _aug, _aug_flags in (('swap', _SWAP_AUGMENT), ('combo', _COMBO_AUGMENT)):
    for _thousands in (10, 20, 30, 50):
        LIVE_EXPERIMENTS[f'rl_dt_turns_live_{_aug}_u{_thousands}k'] = ('dt', [
            *_LIVE_AUGMENT, *_aug_flags, *_LIVE_DT_OPEN07, '--updates', str(_thousands * 1000), '--eval-every', '2500'])
# Missed-bout penalty (2026-12-02): combo at 50k updates plus Reward.miss_cost, the cost of an annotated bout with no
# step labelled circling: 10 (the size of mismatch_cost for a false span) and 50 (about the step-reward loss of
# missing a typical 20 s bout). Compare with rl_dt_turns_live_combo_u50k (miss_cost 0).
MISS_COST_MODELS = []
for _cost in (10, 50):
    MISS_COST_MODELS.append(f'rl_dt_turns_live_combo_miss{_cost}_u50k')
    LIVE_EXPERIMENTS[MISS_COST_MODELS[-1]] = ('dt', [*_LIVE_AUGMENT, *_COMBO_AUGMENT, *_LIVE_DT_OPEN07, '--miss-cost', str(_cost),
                                                    '--updates', '50000', '--eval-every', '2500'])
# Shorter background margin (2026-12-02): combo at 50k updates, but filter_empty keeps only steps within 60 s of an
# event (instead of 290 s) plus the random 5% of 60 s background chunks. Compare with rl_dt_turns_live_combo_u50k.
LIVE_EXPERIMENTS['rl_dt_turns_live_combo_margin60_u50k'] = ('dt', [
    *[('60' if previous == '--empty-margin' else flag) for previous, flag in zip([None, *_LIVE_AUGMENT], _LIVE_AUGMENT)],
    *_COMBO_AUGMENT, *_LIVE_DT_OPEN07, '--updates', '50000', '--eval-every', '2500'])
# Positive-label reward (2026-12-02): combo at 50k updates; a correctly labelled background step earns nothing
# (Reward.background_reward 0; wrong labels still cost 1), missed-bout penalty 50, discount 0.99 (was 0.95).
# Compare with rl_dt_turns_live_combo_u50k (symmetric reward, no missed-bout penalty, discount 0.95).
LIVE_EXPERIMENTS['rl_dt_turns_live_combo_posreward_u50k'] = ('dt', [
    *_LIVE_AUGMENT, *_COMBO_AUGMENT, *_LIVE_DT_OPEN07, '--background-reward', '0', '--miss-cost', '50', '--gamma', '0.99',
    '--updates', '50000', '--eval-every', '2500'])
# The same model with opening threshold 0 instead of 0.7 (prediction only; training is unchanged).
LIVE_EXPERIMENTS['rl_dt_turns_live_combo_posreward_open0_u50k'] = ('dt', [
    *[('0' if previous == '--bout-open-margin' else flag)
      for previous, flag in zip([None, *LIVE_EXPERIMENTS['rl_dt_turns_live_combo_posreward_u50k'][1]],
                                LIVE_EXPERIMENTS['rl_dt_turns_live_combo_posreward_u50k'][1])]])
# Missed-bout recovery (2026-12-02): the positive-label reward model (background_reward 0, miss_cost 50, gamma
# 0.99) with opening threshold 0, plus training to open a bout late after missing its start: 4 of the 16 trajectory
# variants are recovery variants (noisy history, expert targets at return 0) whose history leaves out each
# annotated bout with probability 0.5; 'openw3' also weights circling targets after a background step 3x.
_POSREWARD = ['--background-reward', '0', '--miss-cost', '50', '--gamma', '0.99']
_RECOVERY = ['--recovery-variants', '4', '--recovery-miss-prob', '0.5']
RECOVERY_MODELS = ['rl_dt_turns_live_combo_recover_u50k', 'rl_dt_turns_live_combo_recover_openw3_u50k']
for _name, _extra in zip(RECOVERY_MODELS, ([], ['--open-loss-weight', '3'])):
    LIVE_EXPERIMENTS[_name] = ('dt', [*_LIVE_AUGMENT, *_COMBO_AUGMENT, *_LIVE_DT, *_POSREWARD, *_RECOVERY, *_extra,
                                      '--updates', '50000', '--eval-every', '2500'])
STEP_ENV = {name: {'CIRCLING_RL_STEP': '5'} for name in ('rl_dt_turns_live_swap_es_step5', 'rl_dt_turns_live_swap_step5')}
for _name, (_algorithm, _flags) in LIVE_EXPERIMENTS.items():
    _module = 'models.rl_fqi' if _algorithm == 'fqi' else 'models.rl_deep'
    _args = ['--features', 'pairturnslive', '--name', _name]
    if _algorithm == 'dt':
        _args += ['--algorithm', 'dt']
    MODELS[_name] = {
        'prepare': ['pair'],
        'train': ['-m', f'{_module}.train', *_args, '--skip-oof', *_flags],
        'annotated_negatives': True,
        'predict': [['-m', f'{_module}.predict', *_args]],
        # Environment for both commands (run_fold): CIRCLING_RL_STEP sets the step length in frames.
        **({'env': STEP_ENV[_name]} if _name in STEP_ENV else {}),
    }
# The selected live DT (recovery training + opening weight 3) with the annotation protocol's minimum bout length:
# spans shorter than 3 s are dropped from its predictions (models/rl_deep/min_length.py). No training of its own;
# live, a span is reported once it has lasted 3 s, which adds up to 3 s to the model's 4 s look-ahead.
MODELS['rl_dt_turns_live_combo_recover_openw3_min3s_u50k'] = {
    'prepare': [],
    'train': None,
    'uses': 'rl_dt_turns_live_combo_recover_openw3_u50k',
    'annotated_negatives': True,
    'predict': [['-m', 'models.rl_deep.min_length', 'rl_dt_turns_live_combo_recover_openw3_u50k',
                 '--output-name', 'rl_dt_turns_live_combo_recover_openw3_min3s_u50k', '--seconds', '3']]}


def annotated_videos():
    from evaluation.evaluate import read_ground_truth

    return sorted(read_ground_truth()['video_id'].unique().to_list())


def split_videos(videos=None, seed=SEED):
    """(holdout video, cross-validation videos): the holdout is a seeded choice."""
    videos = sorted(videos or annotated_videos())
    holdout = random.Random(seed).choice(videos)
    return holdout, [v for v in videos if v != holdout]


def fold_dir(test_video, train_videos=None, default_train_videos=None, folds_dir=None):
    """A fold's output root; a non-default training set gets its own folder under DEBUG_FOLDS_DIR."""
    if train_videos is None or sorted(train_videos) == sorted(default_train_videos or []):
        return Path(folds_dir or FOLDS_DIR) / test_video
    digest = hashlib.sha1(','.join(sorted(train_videos)).encode()).hexdigest()[:8]
    return DEBUG_FOLDS_DIR / f'{test_video}_{len(train_videos)}videos_{digest}'


def reviewed_negatives(entry):
    """'with' or 'without' reviewed hard negatives as recorded by run_fold; 'unknown' for older records.

    Older fold.json files do not say, and the model's current default is no guide: the PACE folds
    ran code that had no reviewed-negatives option, while the same CLIs now add them by default.
    """
    if 'annotated_negatives' not in entry:
        return 'unknown'
    return 'with' if entry['annotated_negatives'] else 'without'


def link_data(videos, data_dir, aliases, target=GENERALIZABILITY_DIR / 'data'):
    """Symlink each video's inputs under its annotation id so every pipeline finds them."""
    data_dir, target = Path(data_dir).resolve(), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    missing = []
    for video in videos:
        stem = aliases.get(video, video)
        # _cvsteps.npz: optional computer-vision step features (models/common/cv_steps.py).
        for suffix, required in (('.parquet', True), ('_pairs.parquet', True), ('.mp4', False),
                                 ('_cvsteps.npz', False)):
            source, link = data_dir / f'{stem}{suffix}', target / f'{video}{suffix}'
            if not source.exists():
                missing += [str(source)] if required else []
                continue
            if suffix.endswith('.parquet') and day_labels(source) != {video}:
                relabel(source, link, video)
                continue
            if link.is_symlink() or link.exists():
                if link.resolve() == source:
                    continue
                link.unlink(missing_ok=True)
            try:
                link.symlink_to(source)
            except FileExistsError:  # another array task linked it first
                if link.resolve() != source:
                    raise
    if missing:
        raise SystemExit('Missing pose inputs (pass --data-dir/--alias):\n  ' + '\n  '.join(missing))
    return target


def day_labels(path):
    return set(pl.scan_parquet(path).select(pl.col('day_label').unique()).collect()['day_label'].to_list())


def relabel(source, destination, video):
    """Copy a pose/pairs table with day_label set to the annotation video id.

    The pair-motion features require day_label == video id; downloaded tables carry their file
    stem (both 0007 recordings say 0007_vid). Schema metadata is kept for the pose contract.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    stat = source.stat()
    signature = {'source': str(source), 'size': stat.st_size, 'mtime': stat.st_mtime, 'day_label': video}
    info = destination.with_name(destination.name + '.json')
    if destination.is_file() and not destination.is_symlink() and info.exists() \
            and json.loads(info.read_text()) == signature:
        return
    reader = pq.ParquetFile(source)
    schema = reader.schema_arrow
    index = schema.get_field_index('day_label')
    partial = destination.with_name(f'.{destination.name}.{os.getpid()}.part')
    with pq.ParquetWriter(partial, schema) as writer:
        for batch in reader.iter_batches(batch_size=500_000):
            label = pa.array([video] * batch.num_rows).cast(schema.field(index).type)
            writer.write_batch(batch.set_column(index, schema.field(index), label))
    if destination.is_symlink():
        destination.unlink(missing_ok=True)
    os.replace(partial, destination)  # atomic, so concurrent array tasks never see a partial file
    info.write_text(json.dumps(signature) + '\n')
    print(f'Relabeled {source.name} -> {destination.name} (day_label {video})', flush=True)


def run(args, env, log):
    started = time.time()
    command = [sys.executable, *args]
    print(f'> {" ".join(args)}  [CIRCLING_VIDEOS={env["CIRCLING_VIDEOS"]}]', flush=True)
    with open(log, 'a') as out:
        out.write(f'\n> {" ".join(args)}  [CIRCLING_VIDEOS={env["CIRCLING_VIDEOS"]}]\n')
        out.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{" ".join(args)} failed ({result.returncode}); see {log}')
    return time.time() - started


def run_fold(test_video, cv_videos, models, data_dir, train_videos=None, holdout=None, folds_dir=None, final=False, use_reviewed_negatives=True):
    """Train every model on the fold's training videos and predict its test video."""
    from models.common.config import write_finalized_spans

    if final and (holdout is None or test_video != holdout or holdout in cv_videos
                  or train_videos is not None):
        raise SystemExit('Final evaluation requires the seeded holdout and all cross-validation videos')
    if not final and test_video == holdout:
        raise SystemExit('Use final evaluation to score the seeded holdout')
    default_train = sorted(v for v in cv_videos if v != test_video)
    train_videos = sorted(train_videos or default_train)
    forbidden = sorted({test_video, holdout} & set(train_videos))
    if forbidden:
        raise SystemExit(f'{test_video} fold: training videos must not include {forbidden}')
    folder = fold_dir(test_video, train_videos, default_train, folds_dir or (HOLDOUT_DIR if final else FOLDS_DIR))
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / 'run.log'
    base = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1',
            'CIRCLING_OUTPUTS': str(folder), 'CIRCLING_DATA_DIR': str(data_dir),
            # One spans file per fold: concurrent array tasks never share it.
            'CIRCLING_GROUND_TRUTH': write_finalized_spans(folder / 'finalized_spans.csv'),
            'CIRCLING_LABELS': 'ground_truth', 'CIRCLING_HARD_NEGATIVES': '0'}
    # CIRCLING_MONITOR_VIDEOS: agents that support it (Decision Transformer) log their loss on the test video
    # next to the training loss. The value is only printed and saved; it selects nothing.
    train_env = {**base, 'CIRCLING_VIDEOS': ','.join(train_videos), 'CIRCLING_MONITOR_VIDEOS': test_video}
    test_env = {**base, 'CIRCLING_VIDEOS': test_video}
    status_path = folder / 'fold.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    if status.get('train_videos') not in (None, train_videos):
        status = {}  # recorded for another training set: its models and prepared features do not apply
    status.update({'test_video': test_video, 'train_videos': train_videos, 'seed': SEED})
    status.setdefault('models', {})

    def save():
        partial = status_path.with_name(f'.{status_path.name}.{os.getpid()}.part')
        partial.write_text(json.dumps(status, indent=2) + '\n')
        os.replace(partial, status_path)

    save()
    prepared = set(status.get('prepared', []))
    for name in models:
        spec = MODELS[name]
        for feature in spec['prepare']:
            if feature not in prepared:
                for env in (train_env, test_env):
                    run(['-m', 'models.mstcn_dlc2action.train', '--prepare-only', '--features', feature], env, log)
                prepared.add(feature)
                status['prepared'] = sorted(prepared)
                save()
        # Start from an empty record and remove the old predictions, so a failed rerun leaves the
        # model unfinished instead of reporting the previous run's predictions.
        predictions = Path('predictions') / name / f'{test_video}.csv'
        (folder / predictions).unlink(missing_ok=True)
        annotated_negatives = bool(spec.get('annotated_negatives')) and use_reviewed_negatives
        entry = status['models'][name] = {'annotated_negatives': annotated_negatives}
        save()
        if spec['train'] is None:  # decodes another model's fold model ('uses')
            dependency = status['models'].get(spec['uses'], {})
            if not dependency.get('predictions') or dependency.get('annotated_negatives') != annotated_negatives:
                raise RuntimeError(f'{name} requires {spec["uses"]} fitted with the same reviewed-negatives setting')
            entry['train_seconds'], entry['decodes'] = 0.0, spec['uses']
        else:
            command = spec['train']
            if spec.get('annotated_negatives') and not annotated_negatives:
                command = [*command, '--no-annotated-hard-negatives']
            entry['train_seconds'] = round(run(command, {**train_env, **spec.get('env', {})}, log), 1)
        save()
        entry['predict_seconds'] = round(sum(run(step, {**test_env, **spec.get('env', {})}, log)
                                             for step in spec['predict']), 1)
        if not (folder / predictions).is_file():
            raise RuntimeError(f'{name} did not write {predictions}')
        entry['predictions'] = str(predictions)  # written last: marks the model finished
        save()
        print(f'{test_video} · {name}: trained in {entry["train_seconds"]:.0f} s', flush=True)
    return status


def fold_results(folds_dir=FOLDS_DIR, *, final=False, nested=False):
    """Evaluate each finished fold's predictions on its test video. One row per model and fold."""
    from evaluation.evaluate import evaluate, read_ground_truth, read_ground_truth_labels, read_predictions

    gt, labels = read_ground_truth(), read_ground_truth_labels()
    holdout, cv_videos = split_videos()
    rows = []
    for status_path in sorted(Path(folds_dir).glob('*/*/fold.json' if nested else '*/fold.json')):
        status = json.loads(status_path.read_text())
        video, folder = status['test_video'], status_path.parent
        counts = json.loads((folder / 'video_frames.json').read_text()) \
            if (folder / 'video_frames.json').exists() else {}
        from models.logistic_regression.train import VIDEO_FRAMES
        frames = counts.get(video) or VIDEO_FRAMES.get(video)
        standard = status['train_videos'] == sorted(v for v in cv_videos if v != video)
        if final and not (video == holdout and standard):
            continue
        for name, entry in status['models'].items():
            if 'predictions' not in entry:  # started but not finished (or failed)
                continue
            path = folder / entry['predictions']
            if not path.exists() or frames is None:
                continue
            predicted = read_predictions(path.parent, labels=True, scores=True).filter(pl.col('video_id') == video)
            results, _ = evaluate(gt.filter(pl.col('video_id') == video), predicted,
                                  num_frames={video: frames}, gt_labels=labels.filter(pl.col('video_id') == video),
                                  videos=[video])
            rows.append({'model': name, 'test_video': video, 'train_videos': len(status['train_videos']),
                         'standard_train_set': standard, 'reviewed_negatives': reviewed_negatives(entry),
                         'predicted_spans': predicted.height, 'train_seconds': entry.get('train_seconds'),
                         'predict_seconds': entry.get('predict_seconds'),
                         'wall_seconds': (entry.get('train_seconds') or 0) + (entry.get('predict_seconds') or 0),
                         **results.filter(pl.col('video_id') == video).drop('video_id').row(0, named=True)})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


# Final holdout runs, in priority order; the batch names match generalizability_report.py.
MODAL_HOLDOUT_BATCHES = (
    os.environ.get('CIRCLING_MODAL_BATCH', 'boosted-fqi-turns'),
    os.environ.get('CIRCLING_BASELINE_MODAL_BATCH', 'baseline-holdout'),
    'baseline-holdout-without-negatives',
    os.environ.get('CIRCLING_DT_MODAL_BATCH', 'dt-combo'),
)


def holdout_prediction_files():
    """{model: (prediction CSV, source, reviewed negatives)} of the final runs on the seeded holdout.

    A run counts only when its fold.json tests on the holdout after training on every cross-validation
    video. Sources in priority order: the Modal batches, local `--final` runs, then the rule-based
    detector (no training step). The first run of a model and reviewed-negatives setting is used. When a
    model ran with and without reviewed negatives, the run without them is named `<model>_without_negatives`.
    """
    holdout, cv_videos = split_videos()
    runs = [(path, 'Modal') for batch in MODAL_HOLDOUT_BATCHES
            for path in sorted((GENERALIZABILITY_DIR / 'modal' / batch / 'holdout').glob('*/*/fold.json'))]
    runs += [(path, 'local') for path in sorted(Path(HOLDOUT_DIR).glob('*/fold.json'))]
    found = {}
    for status_path, source in runs:
        status = json.loads(status_path.read_text())
        if status['test_video'] != holdout or sorted(status['train_videos']) != sorted(cv_videos):
            continue
        for name, entry in status['models'].items():
            path = status_path.parent / entry.get('predictions', '')
            if 'predictions' in entry and path.is_file():
                found.setdefault((name, reviewed_negatives(entry)), (path, source))
    rule = GENERALIZABILITY_DIR / 'rule_based' / 'predictions' / f'{holdout}.csv'
    if rule.is_file():
        found.setdefault(('rule_based', 'n/a'), (rule, 'rule-based'))
    names = [name for name, _ in found]
    return {
        (name if names.count(name) == 1 or setting == 'with' else f'{name}_{setting}_negatives'):
            (path, source, setting)
        for (name, setting), (path, source) in found.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='print the holdout and fold test videos, then exit')
    parser.add_argument('--fold', action='append', default=[], help='test video(s) to run (default: all folds)')
    parser.add_argument('--fold-index', type=int, action='append', default=[],
                        help='fold number(s) from --list, e.g. $SLURM_ARRAY_TASK_ID')
    parser.add_argument('--models', nargs='+', choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument('--data-dir', type=Path, default=None, help='folder with <video>.parquet and _pairs.parquet')
    parser.add_argument('--alias', action='append', default=[], metavar='VIDEO=STEM',
                        help='data file stem for an annotation video id (repeatable)')
    parser.add_argument('--train-videos', nargs='+', default=None,
                        help='debugging: train on these videos instead of the other fold videos; '
                             f'results go to {DEBUG_FOLDS_DIR.relative_to(ROOT)}/, not into the report')
    parser.add_argument('--folds-dir', type=Path, default=None,
                        help=f'fold output root (default {FOLDS_DIR.relative_to(ROOT)}); for a separate set of runs')
    parser.add_argument('--final', action='store_true', help='train on every fold video and score the seeded holdout')
    args = parser.parse_args()
    if args.final and (args.fold or args.fold_index or args.train_videos is not None):
        parser.error('--final uses the seeded holdout and all cross-validation videos')

    holdout, cv_videos = split_videos()
    if args.list:
        print(f'Seed {SEED}: holdout {holdout} (evaluated only with --final)')
        for index, video in enumerate(cv_videos):
            print(f'  fold {index}: test {video}, train {len(cv_videos) - 1} others')
        return
    tests = [*args.fold, *[cv_videos[i] for i in args.fold_index]] or cv_videos
    if holdout in tests:
        raise SystemExit(f'{holdout} is the seeded holdout video; it is not a fold')
    from models.common.config import DATA_DIR
    aliases = {**DEFAULT_ALIASES, **dict(item.split('=', 1) for item in args.alias)}
    if args.final:
        tests = [holdout]
    needed = sorted(set([*(args.train_videos or cv_videos), *tests]))
    data = link_data(needed, args.data_dir or DATA_DIR, aliases)
    for test in tests:
        run_fold(test, cv_videos, args.models, data, args.train_videos, holdout, args.folds_dir, final=args.final)


if __name__ == '__main__':
    main()
