"""Calibrated Sequence & Boundary Localizers: BiLSTM+CRF and ActionFormer-Fused.

Strictly contained inside `models/optical-flow/` and imports the official
`ActionFormer` (`LocPointTransformer`) read-only from `models.actionformer.model`.

Provides ONLY the causally calibrated versions of both sequence models:
  1. Calibrated `BiLSTM+CRF`:
     - 2-layer bidirectional LSTM + 2-state linear-chain CRF at 5 Hz (`60 s` windows).
     - Orbit-guarded `OnlineEmissionCalibrator` measures tank active-background shift on
       single-frame emissions (`emit[:, 1] - emit[:, 0]`, immune to CRF quiet-stretch drift)
       and applies the `1x` causal shift post-CRF (`apply_shift_to_post_crf_10hz`).
  2. Calibrated `ActionFormer-fused`:
     - Official `LocPointTransformer` trained on 512-step (`102.4 s`) 5-Hz windows and
       evaluated on fixed 1536-step (`307.2 s`) windows with 1D Weighted Box Fusion (WBF).
     - Proposals are causally calibrated per tank and fused with the calibrated frame
       quality posterior (`proposals_to_spans_calibrated`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import copy
import math
import random
import numpy as np
import torch
import torch.nn as nn

from models.actionformer.model import (
    build_model as af_build_model,
    infer_windows as af_infer_windows,
    suppress_cross_window_duplicates as af_suppress_nms,
)
from lgbm_hmm import (
    SpanDecoderConfig,
    _fast_dir_slice,
    _fast_interval_metrics,
    decode_spans_10hz,
    hmm_smooth_10hz,
)


# -----------------------------------------------------------------------------
# 1. Fixed Grid Constants & Feature Standardizer
# -----------------------------------------------------------------------------

AF_WINDOW_5HZ = 512         # 512 steps @ 5 Hz = 102.4 s training window
AF_STRIDE_5HZ = 256         # 50% overlap (51.2 s)
AF_RAW_STRIDE = 6           # 6 raw 30-fps frames per 5-Hz step
AF_INFER_WIN_5HZ = 1536     # 1536 steps @ 5 Hz = 307.2 s inference window
AF_INFER_STRIDE_5HZ = 1024  # 1024 steps @ 5 Hz = 204.8 s stride
BL_CORE_5HZ = 200           # 200 steps @ 5 Hz = 40.0 s core block
BL_HALO_5HZ = 50            # 50 steps @ 5 Hz  = 10.0 s halo


def fit_standardizer(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    cat = np.concatenate([a[::4] for a in arrays], axis=0).astype(np.float64)
    cat = np.nan_to_num(cat, nan=0.0, posinf=0.0, neginf=0.0)
    mean = cat.mean(axis=0).astype(np.float32)
    std = np.sqrt(np.maximum(cat.var(axis=0), 1e-6)).astype(np.float32)
    return mean, std


def apply_standardizer(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.clip((clean - mean) / std, -8.0, 8.0)


# -----------------------------------------------------------------------------
# 2. Orbit-Guarded Fixed-Tick Causal Emission / Proposal Calibrator
# -----------------------------------------------------------------------------

@dataclass
class EmissionCalConfig:
    ref_q: float = -4.50
    q_pct: float = 75.0           # 75th pct of non-orbit active frames
    gain: float = 1.85            # Aligns attenuated wide-angle tanks to shared threshold band
    min_shift: float = -0.30      # Protects high-activity spawning tanks (0007_vid_day05)
    max_shift: float = 2.85       # Rescues attenuated wide-angle tanks (0031_vid)
    tick_10hz: int = 100          # Fixed 100 steps @ 10 Hz = 300 raw frames = 10.0 s
    sample_stride: int = 3
    max_buffer_samples: int = 50000
    prior_n0: float = 250.0
    min_rel_act: float = 0.25
    max_bg_sg8: float = 0.45      # Excludes sustained 8s circling orbits
    clip_abs: float = 9.5


class OnlineEmissionCalibrator:
    """Chunk-size-invariant causal active-background calibrator returning `(cal_logits, shifts)`."""

    def __init__(self, cfg: EmissionCalConfig):
        self.cfg = cfg
        self.buf: deque[float] = deque(maxlen=int(cfg.max_buffer_samples))
        self.steps_seen: int = 0
        self.bg_seen: int = 0
        self.cur_q: float = float(cfg.ref_q)

    def _recompute_q(self) -> None:
        if len(self.buf) < 15:
            return
        n_obs = float(len(self.buf) * self.cfg.sample_stride)
        w = n_obs / (float(self.cfg.prior_n0) + n_obs)
        arr = np.fromiter(self.buf, dtype=np.float64)
        obs_q = float(np.percentile(arr, float(self.cfg.q_pct)))
        self.cur_q = (1.0 - w) * float(self.cfg.ref_q) + w * obs_q

    def current_shift(self) -> float:
        raw_s = float(self.cfg.gain) * (float(self.cfg.ref_q) - self.cur_q)
        return float(np.clip(raw_s, float(self.cfg.min_shift), float(self.cfg.max_shift)))

    def push_10hz(self,
                  logits_10: np.ndarray,
                  rel_act_10: np.ndarray,
                  sg8_10: np.ndarray,
                  actf4_10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Causally calibrate 10-Hz logits and return `(calibrated_10hz, per_step_shift_10hz)`."""
        n = len(logits_10)
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return z, z

        out = np.empty(n, dtype=np.float32)
        shifts = np.empty(n, dtype=np.float32)
        tick = int(self.cfg.tick_10hz)
        s_stride = int(self.cfg.sample_stride)
        min_ra = float(self.cfg.min_rel_act)
        max_sg8 = float(self.cfg.max_bg_sg8)
        c_lim = float(self.cfg.clip_abs)

        idx = 0
        while idx < n:
            rem = tick - (self.steps_seen % tick)
            step = min(rem, n - idx)
            end_i = idx + step

            sub_l = logits_10[idx:end_i].astype(np.float64)
            sub_ra = rel_act_10[idx:end_i].astype(np.float64)
            sub_sg8 = sg8_10[idx:end_i].astype(np.float64)
            sub_af4 = actf4_10[idx:end_i].astype(np.float64)

            bg_rel = np.flatnonzero((sub_ra >= min_ra) & (sub_sg8 < max_sg8))
            n_bg = len(bg_rel)
            if n_bg > 0:
                first_m = (-self.bg_seen) % s_stride
                sel_rel = bg_rel[first_m::s_stride]
                if len(sel_rel) > 0:
                    self.buf.extend(sub_l[sel_rel].tolist())
                self.bg_seen += n_bg

            if self.steps_seen == 0 and len(self.buf) >= 15:
                self._recompute_q()

            sh = self.current_shift()
            shifts[idx:end_i] = sh
            gate = np.clip(np.maximum(sub_ra, sub_af4) / 0.18, 0.0, 1.0)
            eff_sh = sh * gate if sh > 0.0 else sh
            out[idx:end_i] = np.clip(sub_l + eff_sh, -c_lim, c_lim).astype(np.float32)

            self.steps_seen += step
            if (self.steps_seen % tick) == 0:
                self._recompute_q()
            idx = end_i

        return out, shifts


def compute_orbit_guarded_ref_q(train_logits_10: dict[str, np.ndarray],
                                records: dict[str, dict],
                                i_sg8: int,
                                q_pct: float = 75.0) -> float:
    """Compute leak-free median `q75` of non-orbit active frames across training videos."""
    qs = []
    for vid, lg in train_logits_10.items():
        ra = records[vid]['kin']['ra_10']
        sg8 = records[vid]['x_10hz_clean'][:, i_sg8]
        m = (ra >= 0.25) & (sg8 < 0.45)
        if np.any(m):
            qs.append(float(np.percentile(lg[m], q_pct)))
    return float(np.median(qs)) if qs else -4.50


def apply_emission_calibrator_map(raw_map: dict[str, np.ndarray],
                                  records: dict[str, dict],
                                  i_sg8: int,
                                  ref_q: float,
                                  gain: float = 1.80) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    cal_map: dict[str, np.ndarray] = {}
    sh_arr_map: dict[str, np.ndarray] = {}
    end_sh: dict[str, float] = {}
    for vid, lg in raw_map.items():
        kin = records[vid]['kin']
        sg8 = records[vid]['x_10hz_clean'][:, i_sg8]
        cal = OnlineEmissionCalibrator(EmissionCalConfig(ref_q=ref_q, gain=gain))
        c_arr, s_arr = cal.push_10hz(lg, kin['ra_10'], sg8, kin['af4_10'])
        cal_map[vid] = c_arr
        sh_arr_map[vid] = s_arr
        end_sh[vid] = round(cal.current_shift(), 3)
    return cal_map, sh_arr_map, end_sh


# -----------------------------------------------------------------------------
# 3. Calibrated BiLSTM + 2-State Linear-Chain CRF
# -----------------------------------------------------------------------------

@torch.jit.script
def _crf_logz_batch(emit: torch.Tensor, mask: torch.Tensor,
                    trans: torch.Tensor, start_s: torch.Tensor, end_s: torch.Tensor
                    ) -> torch.Tensor:
    _, seq_len, _ = emit.shape
    t_mat = trans.unsqueeze(0)
    a_cur = start_s.unsqueeze(0) + emit[:, 0, :]
    for t in range(1, seq_len):
        sc = a_cur.unsqueeze(2) + t_mat + emit[:, t, :].unsqueeze(1)
        a_nxt = torch.logsumexp(sc, dim=1)
        a_cur = torch.where(mask[:, t].unsqueeze(1), a_nxt, a_cur)
    return torch.logsumexp(a_cur + end_s.unsqueeze(0), dim=1)


@torch.jit.script
def _crf_fb_batch(emit: torch.Tensor, mask: torch.Tensor,
                  trans: torch.Tensor, start_s: torch.Tensor, end_s: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = emit.shape
    t_mat = trans.unsqueeze(0)
    a_cur = start_s.unsqueeze(0) + emit[:, 0, :]
    alphas = [a_cur]
    for t in range(1, seq_len):
        sc = a_cur.unsqueeze(2) + t_mat + emit[:, t, :].unsqueeze(1)
        a_nxt = torch.logsumexp(sc, dim=1)
        a_cur = torch.where(mask[:, t].unsqueeze(1), a_nxt, a_cur)
        alphas.append(a_cur)
    a_all = torch.stack(alphas, dim=1)
    log_z = torch.logsumexp(a_cur + end_s.unsqueeze(0), dim=1)

    end_b = end_s.unsqueeze(0).expand(bsz, 2)
    b_cur = end_b
    betas = [b_cur]
    for idx in range(seq_len - 1):
        t = seq_len - 2 - idx
        has_nxt = mask[:, t + 1].unsqueeze(1)
        msg = t_mat + (emit[:, t + 1, :] + b_cur).unsqueeze(1)
        b_prev = torch.logsumexp(msg, dim=2)
        b_cur = torch.where(has_nxt, b_prev, end_b)
        betas.append(b_cur)
    betas.reverse()
    b_all = torch.stack(betas, dim=1)
    log_m = a_all + b_all - log_z.view(bsz, 1, 1)
    log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
    return log_m, log_z


@torch.jit.script
def _crf_gold_batch(emit: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor,
                    trans: torch.Tensor, start_s: torch.Tensor, end_s: torch.Tensor
                    ) -> torch.Tensor:
    bsz, seq_len = tags.shape
    b_idx = torch.arange(bsz, device=emit.device)
    score = start_s[tags[:, 0]] + emit[b_idx, 0, tags[:, 0]]
    last_t = tags[:, 0]
    for t in range(1, seq_len):
        m_t = mask[:, t]
        cur_t = tags[:, t]
        step_s = trans[last_t, cur_t] + emit[b_idx, t, cur_t]
        score = score + torch.where(m_t, step_s, torch.zeros_like(step_s))
        last_t = torch.where(m_t, cur_t, last_t)
    return score + end_s[last_t]


class BiLSTMCRF(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 96, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim // 2, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.emission = nn.Linear(hidden_dim, 2)
        self.trans = nn.Parameter(torch.tensor([[0.6, -1.8], [-1.8, 0.6]], dtype=torch.float32))
        self.start_s = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.end_s = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        out, _ = self.lstm(h)
        return self.emission(self.out_ln(out))

    def loss(self, x: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emit = self.encode(x)
        log_z = _crf_logz_batch(emit, mask, self.trans, self.start_s, self.end_s)
        gold = _crf_gold_batch(emit, tags, mask, self.trans, self.start_s, self.end_s)
        lengths = mask.float().sum(dim=1).clamp(min=1.0)
        return ((log_z - gold) / lengths).mean()


def sample_seq_windows_5hz(x_seq: np.ndarray, y_seq: np.ndarray,
                           lgb_logit_seq: np.ndarray,
                           win_len: int = 300,
                           neg_per_video: int = 65,
                           seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract 60-second (300-step @ 5 Hz) positive + hard/random negative windows."""
    n = len(x_seq)
    rng = np.random.default_rng(seed)
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    stride = win_len // 2

    pos_cands = []
    neg_cands = []
    for ws in range(0, max(1, n - win_len + 1), stride):
        we = ws + win_len
        y_sub = y_seq[ws:we]
        if np.any(y_sub > 0):
            pos_cands.append(ws)
        else:
            hardness = float(np.percentile(lgb_logit_seq[ws:we], 95))
            neg_cands.append((hardness, ws))

    for ws in pos_cands:
        samples.append((x_seq[ws:ws + win_len], y_seq[ws:ws + win_len]))

    neg_cands.sort(key=lambda item: -item[0])
    n_want = min(len(neg_cands), max(neg_per_video, int(round(1.4 * len(pos_cands)))))
    n_hard = int(round(0.65 * n_want))
    picked = neg_cands[:n_hard]
    rest = neg_cands[n_hard:]
    if rest and (n_want - n_hard) > 0:
        idx = rng.choice(len(rest), size=min(len(rest), n_want - n_hard), replace=False)
        picked.extend(rest[int(i)] for i in sorted(idx))

    for _, ws in picked:
        samples.append((x_seq[ws:ws + win_len], y_seq[ws:ws + win_len]))
    return samples


def fit_bilstm_crf(fit_wins: list[tuple[np.ndarray, np.ndarray]],
                   val_wins: list[tuple[np.ndarray, np.ndarray]],
                   in_dim: int,
                   device: torch.device,
                   epochs: int = 16,
                   batch_size: int = 32,
                   seed: int = 42) -> BiLSTMCRF:
    """Train 2-layer BiLSTM-CRF with AdamW + cosine schedule + early stopping."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mdl = BiLSTMCRF(in_dim, hidden_dim=96, dropout=0.25).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    def _to_tensors(ws):
        xs = np.stack([w[0] for w in ws], axis=0).astype(np.float32)
        ys = np.stack([w[1] for w in ws], axis=0).astype(np.int64)
        ms = np.ones_like(ys, dtype=bool)
        return (torch.from_numpy(xs).to(device),
                torch.from_numpy(ys).to(device),
                torch.from_numpy(ms).to(device))

    x_tr, y_tr, m_tr = _to_tensors(fit_wins)
    x_va, y_va, m_va = _to_tensors(val_wins) if val_wins else (None, None, None)

    best_val = float('inf')
    best_state = None
    stale = 0
    n_tr = len(fit_wins)

    for ep in range(epochs):
        mdl.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = mdl.loss(x_tr[b], y_tr[b], m_tr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(mdl.parameters(), 3.0)
            opt.step()
        sched.step()

        if x_va is not None:
            mdl.eval()
            with torch.no_grad():
                v_ls = [
                    float(mdl.loss(x_va[i:i + batch_size], y_va[i:i + batch_size], m_va[i:i + batch_size]).item())
                    for i in range(0, len(val_wins), batch_size)
                ]
                v_l = float(np.mean(v_ls))
            if ep >= 3 and v_l < best_val - 1e-4:
                best_val = v_l
                best_state = copy.deepcopy(mdl.state_dict())
                stale = 0
            elif ep >= 3:
                stale += 1
                if stale >= 5:
                    break

    if best_state is not None:
        mdl.load_state_dict(best_state)
    mdl.eval()
    return mdl


def predict_bilstm_fixed_grid_10hz(models: list[BiLSTMCRF],
                                   x_5hz_norm: np.ndarray,
                                   n_10hz: int,
                                   device: torch.device,
                                   prior_shift: float = 0.0) -> np.ndarray:
    """Evaluate BiLSTM-CRF on fixed global 200-step 5-Hz blocks (+50 halo) -> 10-Hz log-odds."""
    n5 = len(x_5hz_norm)
    if n5 == 0 or n_10hz == 0:
        return np.zeros(n_10hz, dtype=np.float32)

    windows, meta = [], []
    pos = 0
    while pos < n5:
        ce = min(n5, pos + BL_CORE_5HZ)
        ws = max(0, pos - BL_HALO_5HZ)
        we = min(n5, ce + BL_HALO_5HZ)
        windows.append(x_5hz_norm[ws:we])
        meta.append((pos, ce, pos - ws, (pos - ws) + (ce - pos)))
        pos = ce

    max_w = max(len(w) for w in windows)
    bsz, d = len(windows), x_5hz_norm.shape[1]
    x_pad = np.zeros((bsz, max_w, d), dtype=np.float32)
    m_pad = np.zeros((bsz, max_w), dtype=bool)
    for i, w in enumerate(windows):
        x_pad[i, :len(w)] = w
        m_pad[i, :len(w)] = True

    logit_sum = np.zeros(n5, dtype=np.float64)
    with torch.no_grad():
        xt = torch.from_numpy(x_pad).to(device)
        mt = torch.from_numpy(m_pad).to(device)
        for mdl in models:
            mdl.to(device).eval()
            emit = mdl.encode(xt)
            log_m, _ = _crf_fb_batch(emit, mt, mdl.trans, mdl.start_s, mdl.end_s)
            lg_pad = (log_m[:, :, 1] - log_m[:, :, 0]).cpu().numpy()
            for i, (cs, ce, rs, re) in enumerate(meta):
                logit_sum[cs:ce] += lg_pad[i, rs:re]
    lg_5 = (logit_sum / float(len(models))) + float(prior_shift)
    idx_5 = np.arange(n5, dtype=np.float64) * 2.0
    idx_10 = np.arange(n_10hz, dtype=np.float64)
    return np.interp(idx_10, idx_5, lg_5).astype(np.float32)


def extract_bilstm_crf_and_emit_10hz(models: list[BiLSTMCRF],
                                     x_5hz_norm: np.ndarray,
                                     n_10hz: int,
                                     device: torch.device,
                                     prior_shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract BOTH post-CRF marginal log-odds AND pre-CRF single-frame emission log-odds in 1 pass."""
    n5 = len(x_5hz_norm)
    if n5 == 0 or n_10hz == 0:
        z = np.zeros(n_10hz, dtype=np.float32)
        return z, z

    windows, meta = [], []
    pos = 0
    while pos < n5:
        ce = min(n5, pos + BL_CORE_5HZ)
        ws = max(0, pos - BL_HALO_5HZ)
        we = min(n5, ce + BL_HALO_5HZ)
        windows.append(x_5hz_norm[ws:we])
        meta.append((pos, ce, pos - ws, (pos - ws) + (ce - pos)))
        pos = ce

    max_w = max(len(w) for w in windows)
    bsz, d = len(windows), x_5hz_norm.shape[1]
    x_pad = np.zeros((bsz, max_w, d), dtype=np.float32)
    m_pad = np.zeros((bsz, max_w), dtype=bool)
    for i, w in enumerate(windows):
        x_pad[i, :len(w)] = w
        m_pad[i, :len(w)] = True

    crf_sum = np.zeros(n5, dtype=np.float64)
    emit_sum = np.zeros(n5, dtype=np.float64)
    with torch.no_grad():
        xt = torch.from_numpy(x_pad).to(device)
        mt = torch.from_numpy(m_pad).to(device)
        for mdl in models:
            mdl.to(device).eval()
            em = mdl.encode(xt)
            em_diff = (em[:, :, 1] - em[:, :, 0]).cpu().numpy()
            log_m, _ = _crf_fb_batch(em, mt, mdl.trans, mdl.start_s, mdl.end_s)
            crf_diff = (log_m[:, :, 1] - log_m[:, :, 0]).cpu().numpy()
            for i, (cs, ce, rs, re) in enumerate(meta):
                emit_sum[cs:ce] += em_diff[i, rs:re]
                crf_sum[cs:ce] += crf_diff[i, rs:re]

    crf_5 = (crf_sum / float(len(models))) + float(prior_shift)
    em_5 = (emit_sum / float(len(models))) + float(prior_shift)
    idx_5 = np.arange(n5, dtype=np.float64) * 2.0
    idx_10 = np.arange(n_10hz, dtype=np.float64)
    return (
        np.interp(idx_10, idx_5, crf_5).astype(np.float32),
        np.interp(idx_10, idx_5, em_5).astype(np.float32),
    )


def apply_shift_to_post_crf_10hz(raw_crf_10: np.ndarray,
                                 shift_10: np.ndarray,
                                 kin: dict,
                                 shift_scale: float = 1.0) -> np.ndarray:
    """Apply `1x` causal emission-measured shift to post-CRF marginal log-odds on active regions."""
    sub_ra = kin['ra_10'].astype(np.float32)
    sub_af4 = kin['af4_10'].astype(np.float32)
    gate = np.clip(np.maximum(sub_ra, sub_af4) / 0.18, 0.0, 1.0)
    sh = float(shift_scale) * shift_10
    eff = np.where(sh > 0.0, sh * gate, sh)
    return np.clip(raw_crf_10 + eff, -10.5, 10.5).astype(np.float32)


def tune_standalone_bilstm_oof(train_vids: list[str],
                               kins: dict[str, dict],
                               gts_merged: dict[str, list[tuple[int, int]]],
                               raw_crf_10: dict[str, np.ndarray],
                               sh_emit_10: dict[str, np.ndarray]) -> tuple[SpanDecoderConfig, float, float]:
    """Tune standalone calibrated BiLSTM+CRF decoder + post-CRF shift scale strictly on OOF videos."""
    best_cfg = SpanDecoderConfig(w_lgb16=0.0, w_lgb4=0.0, w_bilstm=1.0, use_af=False, af_rescue_sc=1.0)
    best_sh_scale = 1.15
    best_obj = -1e9

    for sh_s in (0.85, 1.20, 1.55):
        cal_crf = {
            v: apply_shift_to_post_crf_10hz(raw_crf_10[v], sh_emit_10[v], kins[v], shift_scale=sh_s)
            for v in train_vids
        }
        for l_bias in (-1.2, -0.4, 0.4, 1.2, 2.0):
            probs_map = {
                v: hmm_smooth_10hz(cal_crf[v], logit_bias=l_bias, emit_scale=0.35, switch_cost=5.5)
                for v in train_vids
            }
            for thr_open in (0.50, 0.65, 0.78):
                for thr_close in (0.22, 0.32):
                    for p_gap in (2.4, 4.0):
                        cand = SpanDecoderConfig(
                            w_lgb16=0.0, w_lgb4=0.0, w_bilstm=1.0,
                            logit_bias=l_bias, thr_open=thr_open, thr_close=thr_close,
                            pause_gap_s=p_gap, use_af=False, af_rescue_sc=1.0,
                        )
                        f50s, maps, frms = [], [], []
                        degenerate = False
                        for v in train_vids:
                            sps = decode_spans_10hz(
                                probs_map[v], cal_crf[v], [], kins[v], cand
                            )
                            if len(sps) > 450:
                                degenerate = True
                                break
                            f50, mp, ff = _fast_interval_metrics(sps, gts_merged[v])
                            f50s.append(f50)
                            maps.append(mp)
                            frms.append(ff)
                        if degenerate:
                            continue
                        f50_sorted = sorted(f50s)
                        obj = (0.48 * float(np.mean(f50s))
                               + 0.24 * float(np.mean(f50_sorted[:2]))
                               + 0.18 * float(np.mean(maps))
                               + 0.10 * float(np.mean(frms)))
                        if obj > best_obj:
                            best_obj = obj
                            best_cfg = cand
                            best_sh_scale = sh_s
    return best_cfg, float(best_sh_scale), float(best_obj)


# -----------------------------------------------------------------------------
# 4. Calibrated Official ActionFormer-Fused (`models.actionformer.model`)
# -----------------------------------------------------------------------------

def af_local_targets(spans: list[tuple[float, float]], first: int, length: int) -> torch.Tensor:
    """Clip GT intervals into local `[0, length]` window coordinates."""
    targets = []
    for start, end in spans:
        s_loc = max(float(start - first), 0.0)
        e_loc = min(float(end - first), float(length))
        if e_loc > s_loc:
            targets.append((s_loc, e_loc))
    return torch.as_tensor(targets, dtype=torch.float32).reshape(-1, 2)


def af_val_split(samples: list[dict], fraction: float = 0.18, seed: int = 42
                 ) -> tuple[list[dict], list[dict]]:
    """Stratified train/validation split matching `models.actionformer.train`."""
    if len(samples) < 4 or fraction <= 0.0:
        return list(samples), []
    from sklearn.model_selection import train_test_split
    labels = np.asarray([int(s['segments'].shape[0] > 0) for s in samples])
    idx = np.arange(len(samples))
    strat = labels if min(np.bincount(labels, minlength=2)) >= 2 else None
    fit_i, val_i = train_test_split(idx, test_size=fraction, random_state=seed, stratify=strat)
    return [samples[int(i)] for i in fit_i], [samples[int(i)] for i in val_i]


def _af_validation_loss(model: nn.Module, samples: list[dict], batch_size: int) -> float:
    """Compute validation loss with Dropout/DropPath disabled."""
    stochastic = []
    model.train()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout) or mod.__class__.__name__ in {'DropPath', 'AffineDropPath'}:
            stochastic.append((mod, mod.training))
            mod.eval()
    tot, n_b = 0.0, 0
    try:
        with torch.no_grad():
            for first in range(0, len(samples), batch_size):
                loss = model(samples[first:first + batch_size])['final_loss']
                tot += float(loss.detach().cpu())
                n_b += 1
    finally:
        for mod, tr in stochastic:
            mod.train(tr)
    return tot / max(1, n_b)


def af_train_model(model: nn.Module,
                   samples: list[dict],
                   device: torch.device,
                   epochs: int = 18,
                   batch_size: int = 24,
                   learning_rate: float = 2e-4,
                   weight_decay: float = 1e-4,
                   seed: int = 42,
                   validation_samples: list[dict] | None = None,
                   patience: int = 4,
                   min_epochs: int = 7,
                   checkpoint_start: int = 4) -> None:
    """Train official `LocPointTransformer` matching `models.actionformer.train`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def lr_factor(ep: int) -> float:
        warmup = min(2, max(0, epochs - 1))
        if ep < warmup:
            return (ep + 1) / max(1, warmup)
        prog = (ep - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    val_s = list(validation_samples or [])
    best_loss = float('inf')
    best_state = None
    stale = 0

    for ep in range(epochs):
        shuffled = list(samples)
        random.shuffle(shuffled)
        for first in range(0, len(shuffled), batch_size):
            batch = shuffled[first:first + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = model(batch)['final_loss']
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if val_s:
            v_l = _af_validation_loss(model, val_s, batch_size)
            if (ep + 1) >= checkpoint_start and v_l < best_loss - 1e-6:
                best_loss = v_l
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            elif (ep + 1) >= checkpoint_start:
                stale += 1
            if patience > 0 and stale >= patience and (ep + 1) >= min_epochs:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()


def build_af_samples_for_video(vid: str,
                               x_5hz_norm: np.ndarray,
                               gts: list[dict],
                               lgb_5hz: np.ndarray,
                               neg_per_video: int = 55,
                               seed: int = 42) -> list[dict]:
    """Build 50%-overlapping 512-step (`102.4 s`) ActionFormer training windows."""
    n5 = len(x_5hz_norm)
    rng = np.random.default_rng(seed)
    gt_5hz = [(float(g['start_frame']) / AF_RAW_STRIDE,
               float(g['end_frame'] + 1) / AF_RAW_STRIDE) for g in gts]

    samples: list[dict] = []
    win = AF_WINDOW_5HZ
    used_starts = set()

    for ws in range(0, max(1, n5 - win + 1), AF_STRIDE_5HZ):
        we = min(n5, ws + win)
        t_seg = af_local_targets(gt_5hz, ws, we - ws)
        if len(t_seg) > 0:
            used_starts.add(ws)
            samples.append(dict(
                video=vid,
                feats=torch.from_numpy(x_5hz_norm[ws:we].T.copy()),
                segments=t_seg,
                labels=torch.zeros(len(t_seg), dtype=torch.long),
            ))

    neg_cands = []
    for ws in range(0, max(1, n5 - win + 1), AF_STRIDE_5HZ):
        if ws in used_starts:
            continue
        we = min(n5, ws + win)
        if len(af_local_targets(gt_5hz, ws, we - ws)) > 0:
            continue
        hardness = float(np.percentile(lgb_5hz[ws:we], 95))
        neg_cands.append((hardness, ws, we))

    neg_cands.sort(key=lambda item: -item[0])
    n_want = min(len(neg_cands), max(neg_per_video, int(round(1.3 * len(samples)))))
    n_hard = int(round(0.65 * n_want))
    picked = neg_cands[:n_hard]
    rest = neg_cands[n_hard:]
    if rest and (n_want - n_hard) > 0:
        idx = rng.choice(len(rest), size=min(len(rest), n_want - n_hard), replace=False)
        picked.extend(rest[int(i)] for i in sorted(idx))

    for _, ws, we in picked:
        samples.append(dict(
            video=vid,
            feats=torch.from_numpy(x_5hz_norm[ws:we].T.copy()),
            segments=torch.zeros((0, 2), dtype=torch.float32),
            labels=torch.zeros(0, dtype=torch.long),
        ))
    return samples


def _wbf_1d_ensemble(per_model_props: list[list[tuple[tuple[float, float], float]]],
                     iou_thr: float = 0.45) -> list[tuple[tuple[float, float], float]]:
    """1D Weighted Box Fusion across M ActionFormer models."""
    m_cnt = len(per_model_props)
    if m_cnt == 0:
        return []
    if m_cnt == 1:
        return per_model_props[0]

    flat = []
    for m_id, plist in enumerate(per_model_props):
        for (sf, ef), sc in plist:
            flat.append((float(sc), float(sf), float(ef), m_id))
    flat.sort(key=lambda x: -x[0])

    clusters: list[list[tuple[float, float, float, int]]] = []
    for sc, sf, ef, m_id in flat:
        best_iou, best_c = 0.0, -1
        for ci, cl in enumerate(clusters):
            w_tot = sum(x[0] for x in cl)
            cs = sum(x[0] * x[1] for x in cl) / w_tot
            ce = sum(x[0] * x[2] for x in cl) / w_tot
            inter = max(0.0, min(ef, ce) - max(sf, cs))
            union = max(ef, ce) - min(sf, cs)
            u = inter / union if union > 0.0 else 0.0
            if u >= iou_thr and u > best_iou:
                best_iou, best_c = u, ci
        if best_c >= 0:
            clusters[best_c].append((sc, sf, ef, m_id))
        else:
            clusters.append([(sc, sf, ef, m_id)])

    fused: list[tuple[tuple[float, float], float]] = []
    for cl in clusters:
        best_by_m: dict[int, tuple[float, float, float]] = {}
        for sc, sf, ef, m_id in cl:
            if m_id not in best_by_m or sc > best_by_m[m_id][0]:
                best_by_m[m_id] = (sc, sf, ef)
        vals = list(best_by_m.values())
        w_sum = sum(v[0] for v in vals)
        f_s = sum(v[0] * v[1] for v in vals) / max(w_sum, 1e-8)
        f_e = sum(v[0] * v[2] for v in vals) / max(w_sum, 1e-8)
        f_sc = w_sum / float(m_cnt)
        fused.append(((f_s, f_e), f_sc))
    return af_suppress_nms(fused, iou_threshold=0.35, max_segments=600)


def decode_af_fixed_grid_proposals(models: list,
                                   x_5hz_norm: np.ndarray,
                                   rel_act_5hz: np.ndarray,
                                   num_frames_30hz: int,
                                   device: torch.device,
                                   min_raw_score: float = 0.015) -> list[tuple[tuple[float, float], float]]:
    """Decode fixed global 1536-step 5-Hz ActionFormer windows + NMS + 1D WBF."""
    n5 = len(x_5hz_norm)
    win = AF_INFER_WIN_5HZ
    stride = AF_INFER_STRIDE_5HZ
    if n5 <= win:
        starts = [0]
    else:
        starts = list(range(0, n5 - win + 1, stride))
        if starts[-1] != n5 - win:
            starts.append(n5 - win)

    windows = []
    for s in starts:
        e = min(n5, s + win)
        if float(np.max(rel_act_5hz[s:e])) >= 0.20:
            windows.append((s, x_5hz_norm[s:e]))

    if not windows:
        return []

    per_model: list[list[tuple[tuple[float, float], float]]] = []
    for mdl in models:
        mdl.to(device).eval()
        raw_5hz = af_infer_windows(mdl, windows, device, min_score=min_raw_score)
        m_props = []
        for (s5, e5), sc in raw_5hz:
            sf = max(0.0, float(s5) * AF_RAW_STRIDE)
            ef = min(float(num_frames_30hz), float(e5) * AF_RAW_STRIDE)
            if ef - sf >= 60.0:
                m_props.append(((sf, ef), float(sc)))
        per_model.append(af_suppress_nms(m_props, iou_threshold=0.35, max_segments=600))
    return _wbf_1d_ensemble(per_model, iou_thr=0.45)


def build_calibrated_af_model(in_dim: int) -> nn.Module:
    """Instantiate official `LocPointTransformer` with canonical 5-Hz config."""
    mdl_af, _ = af_build_model(
        in_dim,
        dataset={'max_seq_len': AF_WINDOW_5HZ},
        train_cfg={'cls_prior_prob': 0.01},
        test_cfg={
            'nms_method': 'hard',
            'iou_threshold': 0.35,
            'pre_nms_thresh': 0.02,
            'pre_nms_topk': 100,
            'max_seg_num': 24,
            'min_score': 0.015,
        },
    )
    return mdl_af


def proposals_to_spans_calibrated(proposals: list[tuple[tuple[float, float], float]],
                                  kin: dict,
                                  min_score: float,
                                  min_seconds: float,
                                  merge_seconds: float,
                                  quality_probs_10hz: np.ndarray | None = None,
                                  shift_10hz: np.ndarray | None = None,
                                  af_shift_scale: float = 0.40,
                                  fusion_alpha: float = 0.45) -> list[dict]:
    """Decode `ActionFormer-fused` proposals with causal proposal & quality calibration."""
    n_f = int(kin['num_frames'])
    om_30 = kin['om_30']
    act_30 = kin['act_30']
    dir_thr = float(kin['dir_act_thr'])

    scored_items = []
    for (sf, ef), af_sc in proposals:
        s_i = max(0, int(math.floor(sf)))
        e_i = min(n_f - 1, int(math.ceil(ef)) - 1)
        if e_i <= s_i:
            continue
        dur_s = (e_i - s_i + 1) / 30.0
        if dur_s < min_seconds:
            continue

        sc_c = min(max(float(af_sc), 1e-5), 1.0 - 1e-5)
        if shift_10hz is not None and af_shift_scale > 0.0 and len(shift_10hz) > 0:
            s10 = min(len(shift_10hz) - 1, max(0, s_i // 3))
            sh = float(shift_10hz[s10])
            af_lg = math.log(sc_c / (1.0 - sc_c)) + float(af_shift_scale) * sh
            cal_af_sc = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, af_lg))))
        else:
            cal_af_sc = sc_c

        if quality_probs_10hz is not None and fusion_alpha > 0.0 and len(quality_probs_10hz) > 0:
            s10 = min(len(quality_probs_10hz) - 1, max(0, s_i // 3))
            e10 = min(len(quality_probs_10hz), max(s10 + 1, (e_i + 2) // 3))
            seg_p = quality_probs_10hz[s10:e10]
            p_in = 0.55 * float(seg_p.mean()) + 0.45 * float(np.percentile(seg_p, 85))
            eff_sc = float((cal_af_sc ** (1.0 - fusion_alpha)) * (max(p_in, 1e-4) ** fusion_alpha))
        else:
            eff_sc = float(cal_af_sc)

        if eff_sc >= min_score:
            scored_items.append([s_i, e_i, eff_sc])

    scored_items.sort(key=lambda r: (r[0], r[1], -r[2]))
    if merge_seconds > 0.0 and scored_items:
        gap_f = int(round(merge_seconds * 30.0))
        merged = [scored_items[0]]
        for s_i, e_i, sc in scored_items[1:]:
            ps, pe, psc = merged[-1]
            if s_i - pe - 1 <= gap_f:
                d1 = _fast_dir_slice(om_30, act_30, ps, min(pe + 1, len(om_30)), dir_thr, min_valid=5)
                d2 = _fast_dir_slice(om_30, act_30, s_i, min(e_i + 1, len(om_30)), dir_thr, min_valid=5)
                if d1 is None or d2 is None or d1 == d2:
                    merged[-1][1] = max(pe, e_i)
                    merged[-1][2] = max(psc, sc)
                    continue
            merged.append([s_i, e_i, sc])
        scored_items = merged

    spans = []
    for s_i, e_i, sc in scored_items:
        dur_s = (e_i - s_i + 1) / 30.0
        d = _fast_dir_slice(om_30, act_30, s_i, min(e_i + 1, len(om_30)), dir_thr, min_valid=5)
        spans.append(dict(
            start_frame=int(s_i),
            end_frame=int(e_i),
            direction=d if d is not None else 'CW',
            score=float(sc * math.tanh(max(dur_s, 1.0) / 5.0)),
        ))
    return spans


def tune_af_calibrated_oof(train_vids: list[str],
                           kins: dict[str, dict],
                           gts_merged: dict[str, list[tuple[int, int]]],
                           oof_props: dict[str, list],
                           oof_qprobs_10: dict[str, np.ndarray],
                           oof_shifts_10: dict[str, np.ndarray] | None,
                           af_shift_scales: tuple[float, ...] = (0.20, 0.45),
                           fusion_alphas: tuple[float, ...] = (0.35, 0.50)) -> tuple[dict, float]:
    """Tune standalone calibrated `ActionFormer-fused` thresholds strictly on OOF videos."""
    best_cfg = dict(
        min_score=0.22, min_seconds=2.4, merge_seconds=1.5,
        af_shift_scale=0.35, fusion_alpha=0.45,
    )
    best_obj = -1e9

    for sh_s in af_shift_scales:
        for f_alpha in fusion_alphas:
            for min_sc in (0.12, 0.18, 0.24, 0.30, 0.36, 0.44, 0.52):
                for min_s in (2.4, 3.2):
                    for mrg_s in (0.0, 1.5):
                        f50s, maps, frms = [], [], []
                        degenerate = False
                        for v in train_vids:
                            sh_v = oof_shifts_10[v] if oof_shifts_10 is not None else None
                            sps = proposals_to_spans_calibrated(
                                oof_props[v], kins[v],
                                min_score=min_sc, min_seconds=min_s, merge_seconds=mrg_s,
                                quality_probs_10hz=oof_qprobs_10[v],
                                shift_10hz=sh_v, af_shift_scale=sh_s, fusion_alpha=f_alpha,
                            )
                            if len(sps) > 450:
                                degenerate = True
                                break
                            f50, mp, ff = _fast_interval_metrics(sps, gts_merged[v])
                            f50s.append(f50)
                            maps.append(mp)
                            frms.append(ff)
                        if degenerate:
                            continue
                        f50_sorted = sorted(f50s)
                        obj = (0.48 * float(np.mean(f50s))
                               + 0.24 * float(np.mean(f50_sorted[:2]))
                               + 0.18 * float(np.mean(maps))
                               + 0.10 * float(np.mean(frms)))
                        if obj > best_obj:
                            best_obj = obj
                            best_cfg = dict(
                                min_score=min_sc, min_seconds=min_s, merge_seconds=mrg_s,
                                af_shift_scale=sh_s, fusion_alpha=f_alpha,
                            )
    return best_cfg, float(best_obj)
