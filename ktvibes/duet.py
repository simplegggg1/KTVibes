"""Automatic duet singer & harmony detection using WeSpeaker ECAPA-TDNN512-LM on CPU.

Enhanced LRC voice tags ("v1:", "v2:", etc.) take priority when present (0 ms).
Otherwise, per-line speaker embeddings are extracted on CPU (~1.4-2.5 s per song),
clustered into two singers ordered by median pitch (v1 = lower, v2 = higher),
and lines sitting near the midpoint between both centroids are tagged "both".
A strict separation gate keeps solo songs untagged (normal single colour).
"""
import logging
import math
import os
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WEIGHTS_URL = "https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/main/avg_model.pt"
WEIGHTS_NAME = "ecapa_tdnn512_lm.pt"
SR = 16000
WIN_FRAMES = 200  # 2.0 s at 10 ms hop
STEP_FRAMES = 50  # 0.5 s stride

# Duet detection gates calibrated against ECAPA-TDNN512-LM cosine distances.
MIN_CDIST = 0.56       # minimum cosine distance between v1 and v2 centroids
MIN_SIL = 0.16         # minimum mean cosine silhouette score
MIN_MINOR_SHARE = 0.15 # minority singer must sing at least 15% of fit lines
MIN_MINOR_COUNT = 3    # and at least 3 substantial lines
BOTH_MARGIN = 0.08     # |sim(v2) - sim(v1)| below this -> "both"
BOTH_MIN_SIM = 0.25    # at least one centroid must still match moderately well

_BOTH_TAGS = {"both", "all", "duet", "choir", "v3", "v1000"}
_model = None
_lock = threading.Lock()


def enabled() -> bool:
    """Disable via KTVIBES_DUET=0/false/off/no."""
    value = os.environ.get("KTVIBES_DUET", "").strip().lower()
    return value not in ("0", "false", "off", "no")


def _weights_path() -> Path:
    custom = os.environ.get("KTVIBES_DUET_CACHE", "").strip()
    if custom:
        p = Path(custom)
        return p / WEIGHTS_NAME if p.is_dir() or not p.suffix else p
    candidates = []
    torch_home = os.environ.get("TORCH_HOME", "").strip()
    if torch_home:
        candidates.append(Path(torch_home) / "wespeaker" / WEIGHTS_NAME)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "KTVibes" / "cache" / "models" / "wespeaker" / WEIGHTS_NAME)
    for cand in candidates:
        if cand.is_file():
            return cand
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "cache" / "models" / "wespeaker" / WEIGHTS_NAME


def _ensure_weights() -> Path:
    path = _weights_path()
    if path.is_file() and path.stat().st_size > 10_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    log.info("Downloading duet speaker model to %s", path)
    req = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "KTVibes"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(path)
    return path


def _build_ecapa():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Res2Conv1dReluBn(nn.Module):
        def __init__(self, channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True, scale=4):
            super().__init__()
            self.scale = scale
            self.width = channels // scale
            self.nums = scale if scale == 1 else scale - 1
            self.convs = nn.ModuleList([
                nn.Conv1d(self.width, self.width, kernel_size, stride, padding, dilation, bias=bias)
                for _ in range(self.nums)
            ])
            self.bns = nn.ModuleList([nn.BatchNorm1d(self.width) for _ in range(self.nums)])

        def forward(self, x):
            out = []
            spx = torch.split(x, self.width, 1)
            sp = spx[0]
            for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
                if i >= 1:
                    sp = sp + spx[i]
                sp = bn(F.relu(conv(sp)))
                out.append(sp)
            if self.scale != 1:
                out.append(spx[self.nums])
            return torch.cat(out, dim=1)

    class Conv1dReluBn(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True):
            super().__init__()
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
            self.bn = nn.BatchNorm1d(out_channels)

        def forward(self, x):
            return self.bn(F.relu(self.conv(x)))

    class SE_Connect(nn.Module):
        def __init__(self, channels, se_bottleneck_dim=128):
            super().__init__()
            self.linear1 = nn.Linear(channels, se_bottleneck_dim)
            self.linear2 = nn.Linear(se_bottleneck_dim, channels)

        def forward(self, x):
            out = x.mean(dim=2)
            out = torch.sigmoid(self.linear2(F.relu(self.linear1(out))))
            return x * out.unsqueeze(2)

    class SE_Res2Block(nn.Module):
        def __init__(self, channels, kernel_size, stride, padding, dilation, scale):
            super().__init__()
            self.se_res2block = nn.Sequential(
                Conv1dReluBn(channels, channels, kernel_size=1, stride=1, padding=0),
                Res2Conv1dReluBn(channels, kernel_size, stride, padding, dilation, scale=scale),
                Conv1dReluBn(channels, channels, kernel_size=1, stride=1, padding=0),
                SE_Connect(channels),
            )

        def forward(self, x):
            return x + self.se_res2block(x)

    class ASTP(nn.Module):
        def __init__(self, in_dim, bottleneck_dim=128, global_context_att=False):
            super().__init__()
            self.in_dim = in_dim
            self.global_context_att = global_context_att
            self.linear1 = nn.Conv1d(in_dim * 3 if global_context_att else in_dim, bottleneck_dim, kernel_size=1)
            self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1)

        def forward(self, x):
            if self.global_context_att:
                c_mean = x.mean(dim=-1, keepdim=True).expand_as(x)
                c_std = torch.sqrt(x.var(dim=-1, keepdim=True) + 1e-7).expand_as(x)
                x_in = torch.cat((x, c_mean, c_std), dim=1)
            else:
                x_in = x
            alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x_in))), dim=2)
            mean = torch.sum(alpha * x, dim=2)
            var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
            std = torch.sqrt(var.clamp(min=1e-7))
            return torch.cat([mean, std], dim=1)

        def get_out_dim(self):
            return 2 * self.in_dim

    class ECAPA_TDNN_GLOB_c512(nn.Module):
        def __init__(self, feat_dim=80, embed_dim=192):
            super().__init__()
            channels = 512
            self.layer1 = Conv1dReluBn(feat_dim, channels, kernel_size=5, padding=2)
            self.layer2 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=2, dilation=2, scale=8)
            self.layer3 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=3, dilation=3, scale=8)
            self.layer4 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=4, dilation=4, scale=8)
            out_channels = 512 * 3
            self.conv = nn.Conv1d(channels * 3, out_channels, kernel_size=1)
            self.pool = ASTP(in_dim=out_channels, global_context_att=True)
            self.bn = nn.BatchNorm1d(self.pool.get_out_dim())
            self.linear = nn.Linear(self.pool.get_out_dim(), embed_dim)

        def forward(self, x):
            x = x.permute(0, 2, 1)  # (B, T, F) -> (B, F, T)
            o1 = self.layer1(x)
            o2 = self.layer2(o1)
            o3 = self.layer3(o2)
            o4 = self.layer4(o3)
            out = self.conv(torch.cat([o2, o3, o4], dim=1))
            out = self.linear(self.bn(self.pool(F.relu(out))))
            return F.normalize(out, p=2, dim=1)

    return ECAPA_TDNN_GLOB_c512()


def _load():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                path = _ensure_weights()
                model = _build_ecapa()
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and "state_dict" in ckpt:
                    ckpt = ckpt["state_dict"]
                result = model.load_state_dict(ckpt, strict=False)
                if result.missing_keys:
                    raise RuntimeError(f"ECAPA checkpoint missing keys: {result.missing_keys[:5]}")
                model.eval()
                _model = model
    return _model


def warm():
    """Preload the duet model on CPU if enabled."""
    if enabled():
        _load()


def _natural_key(tag: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", tag.casefold())]


def _normalize_lrc_voices(lines: list[dict]) -> bool:
    """Use Enhanced LRC voice tags (v1:, v2:, v3:) when at least two distinct singers are tagged.

    Returns True when LRC tags fully determined the song (skipping audio clustering).
    """
    text_lines = [line for line in lines if line.get("text")]
    tagged = [line for line in text_lines if line.get("voice")]
    if not tagged:
        return False
    distinct = sorted({str(line["voice"]).strip().casefold() for line in tagged}, key=_natural_key)
    if len(distinct) < 2:
        for line in lines:
            line.pop("voice", None)
        return len(tagged) >= max(1, len(text_lines) * 0.5)
    singers = [tag for tag in distinct if tag not in _BOTH_TAGS]
    mapping = {}
    if len(singers) >= 1:
        mapping[singers[0]] = "v1"
    if len(singers) >= 2:
        mapping[singers[1]] = "v2"
    for tag in distinct:
        if tag not in mapping:
            mapping[tag] = "both"
    for line in lines:
        raw = line.get("voice")
        if raw is not None:
            line["voice"] = mapping.get(str(raw).strip().casefold(), "both")
    return True


def _trim_silence(wav: np.ndarray, frame_len: int = 480) -> np.ndarray:
    n = len(wav) // frame_len
    if n < 2:
        return wav
    frames = wav[: n * frame_len].reshape(n, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    peak = float(np.percentile(rms, 95))
    thresh = max(0.003, peak * 0.10)
    keep = rms >= thresh
    if not np.any(keep):
        return wav
    return frames[keep].reshape(-1)


def _estimate_f0_and_rms(wav: np.ndarray, sr: int = SR) -> tuple[float, float]:
    win = 1024
    hop = 320
    if len(wav) < win:
        return 0.0, -60.0
    n_frames = 1 + (len(wav) - win) // hop
    min_lag = int(sr / 650)
    max_lag = int(sr / 75)
    f0s, rms_list = [], []
    hann = np.hanning(win).astype(np.float32)
    for i in range(n_frames):
        frame = wav[i * hop : i * hop + win]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        rms_list.append(rms)
        if rms < 0.01:
            continue
        spec = np.fft.rfft(frame * hann, n=2048)
        ac = np.fft.irfft(np.abs(spec) ** 2, n=2048)[: max_lag + 1]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        seg = ac[min_lag : max_lag + 1]
        idx = int(np.argmax(seg))
        if seg[idx] >= 0.45:
            f0s.append(sr / (min_lag + idx))
    rms_db = 20.0 * math.log10(max(float(np.mean(rms_list)) if rms_list else 0.0, 1e-6))
    return (float(np.median(f0s)) if f0s else 0.0), rms_db


def _spherical_kmeans(X: np.ndarray, k: int = 2, n_init: int = 12, iters: int = 30):
    rng = np.random.default_rng(42)
    n = len(X)
    best_labels, best_centers, best_score = None, None, -1e9
    for _ in range(n_init):
        idx0 = int(rng.integers(n))
        centers = [X[idx0]]
        for _ in range(1, k):
            sims = np.max(np.stack([X @ c for c in centers], axis=1), axis=1)
            dists = np.clip(1.0 - sims, 0.0, 2.0) ** 2
            s = dists.sum()
            pick = int(rng.integers(n)) if s <= 1e-12 else int(rng.choice(n, p=dists / s))
            centers.append(X[pick])
        C = np.stack(centers, axis=0)
        labels = np.zeros(n, dtype=int)
        for it in range(iters):
            new_labels = np.argmax(X @ C.T, axis=1)
            if it > 0 and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    m = X[mask].mean(axis=0)
                    C[j] = m / max(float(np.linalg.norm(m)), 1e-9)
        score = float(np.sum(np.sum(X * C[labels], axis=1)))
        if score > best_score:
            best_score, best_labels, best_centers = score, labels.copy(), C.copy()
    return best_labels, best_centers


def _cosine_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(X) <= len(uniq):
        return 0.0
    D = np.clip(1.0 - (X @ X.T), 0.0, 2.0)
    sils = []
    for i in range(len(X)):
        c = labels[i]
        same = labels == c
        same[i] = False
        if not np.any(same):
            sils.append(0.0)
            continue
        a = float(np.mean(D[i, same]))
        b = min(float(np.mean(D[i, labels == o])) for o in uniq if o != c)
        sils.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(sils))


def _extract_features(lines: list[dict], samples: np.ndarray, rate: int) -> list[dict]:
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi

    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    mono = np.asarray(mono, dtype=np.float32)
    wav = torchaudio.functional.resample(torch.from_numpy(mono), rate, SR).numpy() if rate != SR else mono

    meta_items, all_wins, ranges = [], [], []
    for idx, line in enumerate(lines):
        units = line.get("units") or []
        if not units or not line.get("text"):
            continue
        t0, t1 = float(units[0][1]), float(units[-1][2])
        dur = t1 - t0
        if dur < 0.35:
            continue
        a, b = max(0, int(round(t0 * SR))), min(len(wav), int(round(t1 * SR)))
        seg = wav[a:b]
        if len(seg) < int(0.35 * SR):
            continue
        f0, rms_db = _estimate_f0_and_rms(seg, SR)
        if rms_db <= -55.0:
            continue
        # Stereo side/mid energy ratio (0 for mono) catches wide/panned overlapping vocals.
        if samples.ndim == 2 and samples.shape[1] >= 2:
            a_s, b_s = max(0, int(round(t0 * rate))), min(len(samples), int(round(t1 * rate)))
            if b_s > a_s:
                st = samples[a_s:b_s]
                mid = 0.5 * (st[:, 0] + st[:, 1])
                side = 0.5 * (st[:, 0] - st[:, 1])
                side_mid = float(np.mean(side ** 2) / (np.mean(mid ** 2) + 1e-9))
            else:
                side_mid = 0.0
        else:
            side_mid = 0.0
        trimmed = _trim_silence(seg)
        if len(trimmed) < int(0.3 * SR):
            trimmed = seg
        t = torch.from_numpy(trimmed.astype(np.float32)).unsqueeze(0) * 32768.0
        mat = kaldi.fbank(
            t,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=SR,
            window_type="hamming",
            use_energy=False,
        )
        mat = (mat - mat.mean(dim=0)).numpy()
        start_w = len(all_wins)
        if len(mat) <= WIN_FRAMES:
            reps = int(math.ceil(WIN_FRAMES / max(len(mat), 1)))
            all_wins.append(np.tile(mat, (reps, 1))[:WIN_FRAMES])
        else:
            for pos in range(0, len(mat) - WIN_FRAMES + 1, STEP_FRAMES):
                all_wins.append(mat[pos : pos + WIN_FRAMES])
            if (len(mat) - WIN_FRAMES) % STEP_FRAMES != 0:
                all_wins.append(mat[-WIN_FRAMES:])
        end_w = len(all_wins)
        ranges.append((start_w, end_w))
        meta_items.append({
            "index": idx,
            "t0": t0,
            "t1": t1,
            "dur": dur,
            "f0": f0,
            "rms_db": rms_db,
            "side_mid": side_mid,
            "over": line.get("over") is not None,
        })

    if not all_wins:
        return []
    batch = np.stack(all_wins, axis=0)
    model = _load()
    outs = []
    with torch.no_grad():
        for i in range(0, len(batch), 64):
            x = torch.from_numpy(batch[i : i + 64])
            outs.append(model(x).numpy())
    win_embeds = np.concatenate(outs, axis=0)
    for item, (a, b) in zip(meta_items, ranges):
        m = win_embeds[a:b].mean(axis=0)
        item["embed"] = m / max(float(np.linalg.norm(m)), 1e-9)
    return meta_items


def _assign_voices(lines: list[dict], features: list[dict]) -> list[dict]:
    """Cluster per-line embeddings into v1 (first singer, Blue), v2 (second, Pink), and both (Green)."""
    fit = [f for f in features if f["dur"] >= 1.0 and not f["over"] and f["rms_db"] > -50.0]
    if len(fit) < 6:
        return lines

    E_fit = np.stack([f["embed"] for f in fit], axis=0)
    labels, centers = _spherical_kmeans(E_fit, k=2)
    # Order v1 = singer who enters first (matching karaoke convention: Singer 1 = Blue, Singer 2 = Pink).
    t_0 = sorted(fit[i]["t0"] for i in range(len(fit)) if labels[i] == 0)[:3]
    t_1 = sorted(fit[i]["t0"] for i in range(len(fit)) if labels[i] == 1)[:3]
    first_0 = float(np.median(t_0)) if t_0 else float("inf")
    first_1 = float(np.median(t_1)) if t_1 else float("inf")
    if first_0 > first_1:
        labels = 1 - labels
        centers = centers[::-1]

    cdist = float(1.0 - (centers[0] @ centers[1]))
    sil = _cosine_silhouette(E_fit, labels)
    count0, count1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
    minor_count = min(count0, count1)
    minor_share = minor_count / len(labels)
    if cdist < MIN_CDIST or sil < MIN_SIL or minor_share < MIN_MINOR_SHARE or minor_count < MIN_MINOR_COUNT:
        return lines

    fit_margins = (E_fit @ centers[1]) - (E_fit @ centers[0])
    pure = []
    for j, sign in ((0, -1.0), (1, 1.0)):
        idx_j = np.flatnonzero(labels == j)
        scores_j = sign * fit_margins[idx_j]
        if len(idx_j) >= 4:
            cutoff = float(np.percentile(scores_j, 35))
            keep_j = idx_j[scores_j >= cutoff]
            if len(keep_j) >= 2:
                idx_j = keep_j
        m = E_fit[idx_j].mean(axis=0)
        pure.append(m / max(float(np.linalg.norm(m)), 1e-9))
    pure_centers = np.stack(pure, axis=0)

    E_all = np.stack([f["embed"] for f in features], axis=0)
    sims = E_all @ pure_centers.T
    margins = sims[:, 1] - sims[:, 0]
    best = np.maximum(sims[:, 0], sims[:, 1])

    # Per-singer solo baselines (top half highest-margin lines) catch harmonies where one singer leads louder.
    solo_stats = {}
    for j, sign in ((0, -1.0), (1, 1.0)):
        idx_j = [i for i in range(len(features)) if (margins[i] < 0 if j == 0 else margins[i] > 0) and not features[i]["over"] and features[i]["dur"] >= 1.0]
        if idx_j:
            idx_j.sort(key=lambda i: sign * margins[i], reverse=True)
            top = idx_j[: max(2, len(idx_j) // 2)]
            other = 1 - j
            solo_stats[j] = (
                float(np.median([sims[i, other] for i in top])),
                float(np.median([features[i]["rms_db"] for i in top])),
                float(np.median([features[i].get("side_mid", 0.0) for i in top])),
            )

    voices = []
    for i, f in enumerate(features):
        primary = 1 if margins[i] > 0 else 0
        other = 1 - primary
        s_other = float(sims[i, other])
        sm = float(f.get("side_mid", 0.0))
        rms = float(f["rms_db"])
        balanced_both = abs(margins[i]) < BOTH_MARGIN and best[i] >= BOTH_MIN_SIM
        ensemble_both = False
        wide_overlap = False
        if primary in solo_stats:
            other_med, rms_med, sm_med = solo_stats[primary]
            ensemble_both = s_other >= max(0.18, other_med + 0.11) and (
                rms >= rms_med + 1.8 or sm >= max(0.025, sm_med * 1.6)
            )
            wide_overlap = sm >= max(0.12, sm_med * 3.0) and rms >= rms_med - 2.0
        if balanced_both or ensemble_both or wide_overlap:
            voices.append("both")
        else:
            voices.append("v2" if primary == 1 else "v1")

    # Smooth isolated low-margin outliers sandwiched between confident identical neighbors.
    smoothed = list(voices)
    for k in range(1, len(features) - 1):
        if voices[k] == "both" or features[k]["over"] or abs(margins[k]) >= 0.18:
            continue
        prev_v, next_v = voices[k - 1], voices[k + 1]
        if prev_v in ("v1", "v2") and prev_v == next_v:
            gap_prev = features[k]["t0"] - features[k - 1]["t1"]
            gap_next = features[k + 1]["t0"] - features[k]["t1"]
            if abs(margins[k - 1]) >= 0.20 and abs(margins[k + 1]) >= 0.20 and gap_prev <= 4.0 and gap_next <= 4.0:
                smoothed[k] = prev_v

    assigned = {}
    for f, voice in zip(features, smoothed):
        lines[f["index"]]["voice"] = voice
        assigned[f["index"]] = voice

    # Propagate nearest singer to any very short/quiet lyric line skipped during extraction.
    if assigned:
        known = sorted(assigned)
        for idx, line in enumerate(lines):
            if idx in assigned or not line.get("text") or not line.get("units"):
                continue
            nearest = min(known, key=lambda j: abs(j - idx))
            line["voice"] = assigned[nearest]
    return lines


def detect(lines: list[dict], samples: np.ndarray, rate: int) -> list[dict]:
    """Tag duet lyric lines in place with voice='v1' (lower), 'v2' (higher), or 'both'."""
    if not lines or not enabled():
        return lines
    if _normalize_lrc_voices(lines):
        return lines
    features = _extract_features(lines, samples, rate)
    return _assign_voices(lines, features)
