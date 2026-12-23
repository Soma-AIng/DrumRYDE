# SPDX-License-Identifier: GPL-3.0-only
# Portions adapted from the Audio Degradation Toolbox (GPL-2.0-or-later).
# This file copyright 2013 Sebastian Ewert, Matthias Mauch and QMUL.
# Modified by DrumRYDE contributors, 2026-12-23. Python filtering, clipping
# and compression adaptations. See THIRD_PARTY.md and LICENSES/GPL-3.0.txt.
# Distributed without warranty, including merchantability or fitness for a particular purpose.
"""Degradation units.

Every function takes a mono float32 waveform at 44.1 kHz. `apply` picks a unit by the `kind` of a grid entry in configs/main.yaml.
If a result exceeds full scale, one common gain is applied to the whole waveform. Units that add delay (DRC, MP3)
are compensated so the original annotations stay aligned.
"""
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter
from scipy.signal.windows import hamming

SR = 44100


def load_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import soxr
        y = soxr.resample(y, sr, SR, quality="HQ").astype(np.float32)
    return y


def peak_norm(y):
    """Scale so that the peak is 1 (Audio Degradation Toolbox, adthelper_normalizeAudio)."""
    peak = float(np.max(np.abs(y)))
    return (y / peak).astype(np.float32) if peak > 0 else y.astype(np.float32)


def peak_safe(y):
    peak = float(np.max(np.abs(y)))
    return (y / peak).astype(np.float32) if peak > 1.0 else y.astype(np.float32)


# ---------------- additive ----------------
def mix_at_snr(x, n, snr_db):
    """SNR = 10 log10(P_x / P_n) with powers averaged over the whole signal. Only n is scaled. Returns (y, info)."""
    n = n[: len(x)]
    if len(n) < len(x):
        n = np.pad(n, (0, len(x) - len(n)))
    px, pn = float(np.mean(x ** 2)), float(np.mean(n ** 2))
    if px <= 0 or pn <= 0:
        raise ValueError("signal or noise has zero power")
    y = x + np.sqrt(px / (pn * 10 ** (snr_db / 10))) * n
    peak = float(np.max(np.abs(y)))
    gain = 1.0 / peak if peak > 1.0 else 1.0
    return (y * gain).astype(np.float32), {"snr": float(snr_db), "gain": gain}


def white(n_samples, rng):
    return rng.standard_normal(n_samples).astype(np.float32)


def pink(n_samples, rng):
    """1/f power spectrum: white Gaussian weighted by 1/sqrt(f) in the frequency domain (DC = 0), unit variance."""
    X = np.fft.rfft(rng.standard_normal(n_samples))
    f = np.fft.rfftfreq(n_samples, d=1.0 / SR)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0.0
    y = np.fft.irfft(X, n=n_samples)
    return (y / (np.std(y) + 1e-12)).astype(np.float32)


class FilePool:
    """Noise files listed one path per line (relative to `root`). A file shorter than the segment is tiled."""

    def __init__(self, list_path, root=""):
        self.paths = [os.path.join(root, l.strip()) for l in open(list_path) if l.strip()]
        self.cache = {}

    def segment(self, n_samples, rng, index=None, offset=None):
        """Returns (segment, file index, start sample). Random when index or offset is None. All-zero segments are redrawn."""
        for _ in range(10):
            i = int(rng.integers(len(self.paths))) if index is None else index
            if i not in self.cache:
                self.cache[i] = load_audio(self.paths[i])
            y = self.cache[i]
            if len(y) < n_samples:
                y = np.tile(y, int(np.ceil(n_samples / len(y))))
            off = int(rng.integers(0, len(y) - n_samples + 1)) if offset is None else offset
            seg = y[off: off + n_samples]
            if np.any(seg != 0):
                return seg, i, off
            index = None
        raise RuntimeError("no non-zero noise segment found")


def babble(pool, x, rng, talkers, talker_snrs):
    """Interfering speech as in Kaldi augment_data_dir.py: the number of talkers and per-talker SNRs are drawn uniformly,
    files are drawn with replacement and used from the start, and each talker is scaled against the signal power.
    The caller then mixes the sum at the grid SNR. Returns (waveform, record)."""
    px = float(np.mean(x.astype(np.float64) ** 2))
    k = int(rng.choice(talkers))
    acc = np.zeros(len(x), dtype=np.float64)
    files, snrs = [], []
    for _ in range(k):
        seg, fi, _ = pool.segment(len(x), rng, index=int(rng.integers(len(pool.paths))), offset=0)
        s = int(rng.choice(talker_snrs))
        pn = float(np.mean(seg.astype(np.float64) ** 2)) + 1e-12
        acc += np.sqrt(10 ** (-s / 10) * px / pn) * seg
        files.append(pool.paths[fi]); snrs.append(s)
    return acc.astype(np.float32), {"n_talkers": k, "talker_snrs": ";".join(map(str, snrs)), "files": ";".join(files)}


# ---------------- convolutive ----------------
def load_rir(path, direct_ms=5.0, thresh_db=-20.0):
    """Place the direct path (first sample above -20 dB of the peak) at time zero and set the energy of its first 5 ms to 1."""
    h = load_audio(path)
    t0 = int(np.argmax(np.abs(h) > np.max(np.abs(h)) * 10 ** (thresh_db / 20)))
    h = h[t0:]
    e = np.sqrt(np.sum(h[: int(direct_ms * SR / 1000)] ** 2)) + 1e-12
    return (h / e).astype(np.float32)


def device_response(x, h):
    """Device (microphone) response, as in the Audio Degradation Toolbox applyImpulseResponse: convolve, keep the original
    length, normalize the peak to 1. The response is aligned by the same direct-path rule as room responses (load_rir)."""
    return peak_norm(fftconvolve(x, h)[: len(x)])


def reverb(x, h):
    """Convolve the whole track and trim to the original length."""
    return peak_safe(fftconvolve(x, h)[: len(x)])


def lowpass_resample(x, fs):
    """Resampling round trip 44.1 kHz -> fs -> 44.1 kHz (as in URGENT, librosa kaiser_best). Effective cutoff = fs / 2."""
    import librosa
    y = librosa.resample(x.astype(np.float32), orig_sr=SR, target_sr=fs, res_type="kaiser_best")
    y = librosa.resample(y, orig_sr=fs, target_sr=SR, res_type="kaiser_best")[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return peak_safe(y)


def highpass_fir(x, stop_hz, pass_hz):
    """Port of Audio Degradation Toolbox applyHighpassFilter: Hamming-windowed sinc, cutoff = mean of the two edges,
    group delay compensated, clipped to ±1 and scaled by 0.999."""
    if stop_hz >= pass_hz:
        raise ValueError("stop edge must be below pass edge")
    w_stop, w_pass = stop_hz / SR * 2 * np.pi, pass_hz / SR * 2 * np.pi
    order = int(np.ceil(3.32 * np.pi / abs(w_stop - w_pass)))
    m = np.arange(2 * order + 1) - order
    w_c = (w_stop + w_pass) / 2
    hd = -w_c / np.pi * np.sinc(w_c / np.pi * m)
    hd[order] += 1.0
    y = fftconvolve(x.astype(np.float64), hd * hamming(2 * order + 1, sym=True))[order: order + len(x)]
    return (np.clip(y, -1.0, 1.0) * 0.999).astype(np.float32)


# ---------------- nonlinear ----------------
def clip_percent(x, percent):
    """Audio Degradation Toolbox applyClippingAlternative: scale so that the top `percent` % of |x| exceed 1, then clip to ±1."""
    s = np.sort(np.abs(x))
    divisor = max(float(np.min(s[int(round((1 - percent / 100.0) * len(s))):])), 1e-12)
    return np.clip(x / divisor, -1.0, 1.0).astype(np.float32)


def drc(x, slope, threshold_db, forgetting_s, attack_s=0.01, release_s=0.01, delay_s=0.01):
    """Port of Audio Degradation Toolbox applyDynamicRangeCompression (attack == release branch): smoothed RMS in dB,
    gain reduction above the threshold by `slope`, smoothed gain applied to the delayed input, delay removed, peak normalized."""
    AT = 1 - np.exp(-2.2 / (SR * attack_s))
    if abs(AT - (1 - np.exp(-2.2 / (SR * release_s)))) >= 1e-12:
        raise NotImplementedError("only attack == release is implemented")
    FT = 1 - np.exp(-2.2 / (SR * forgetting_s))
    delay = int(np.floor(delay_s * SR))
    x64 = x.astype(np.float64)
    running_db = 10 * np.log10(np.maximum(lfilter([FT], [1, -(1 - FT)], x64 ** 2), 1e-30))
    pre_gain = 10 ** (np.minimum(0.0, slope * (threshold_db - running_db)) / 20)
    gain = lfilter([AT], [1, -(1 - AT)], np.concatenate([[1 / AT], pre_gain[1:]]))
    y = gain * np.concatenate([np.zeros(delay), x64[: len(x64) - delay]])
    return peak_norm(np.concatenate([y[delay:], np.zeros(delay)]))


def mp3_roundtrip(x, kbps, encode_sr=None):
    """ffmpeg libmp3lame CBR encode and decode. The encoder delay is measured by cross-correlation over the first 10 s
    and removed. Returns (waveform, delay in samples).
    encode_sr: encode at this sampling rate and decode back to 44.1 kHz. LAME does not accept bit rates below 32 kb/s at
    44.1 kHz, so low bit rates are encoded at a lower rate (the bandwidth narrows with it, as in real low-bit-rate files)."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in.wav"), os.path.join(d, "out.mp3")
        sf.write(src, x, SR, subtype="PCM_16")
        rate = ["-ar", str(int(encode_sr))] if encode_sr else []
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, *rate, "-codec:a", "libmp3lame", "-b:a", f"{kbps}k", dst], check=True)
        if encode_sr:
            wav = os.path.join(d, "out.wav")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", dst, "-ar", str(SR), "-ac", "1", wav], check=True)
            dst = wav
        y, sr = sf.read(dst, dtype="float32", always_2d=True)
    if sr != SR:
        raise RuntimeError(f"unexpected decoder sample rate {sr}")
    y = y.mean(axis=1)
    n = min(len(x), len(y), SR * 10)
    lag = int(np.argmax(fftconvolve(y[:n], x[:n][::-1], mode="full")) - (n - 1))
    y = y[lag:] if lag > 0 else np.concatenate([np.zeros(-lag, dtype=np.float32), y])
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return peak_safe(y), lag


# ---------------- musical context ----------------
def fit_length(v, n):
    """Zero-pad or trim to n samples."""
    v = np.asarray(v, dtype=np.float32)
    return v[:n] if len(v) >= n else np.pad(v, (0, n - len(v)))


def dar_mix(drums, acc, level, n):
    """Drum-to-accompaniment ratio. Both stems are first fitted to the mix length n, so the accompaniment continues after
    the drum stem ends (STAR drum stems can be shorter than the mix). The drums are kept as they are, only the accompaniment
    is scaled, and powers are averaged over the whole track. level "only" = drums alone."""
    d = fit_length(drums, n)
    rec = {"drums_len_s": round(len(drums) / SR, 3), "acc_len_s": round(len(acc) / SR, 3)}
    if level == "only":
        return peak_safe(d), rec
    y, info = mix_at_snr(d, fit_length(acc, n), float(level))
    return y, dict(info, **rec)


# ---------------- dispatch ----------------
def load_pools(cfg_pools):
    """configs/main.yaml `pools` ({name: {list, root}}) -> {name: FilePool, "rir": [(path, RT60, response)]}."""
    pools = {}
    for name, c in (cfg_pools or {}).items():
        if name in ("rir", "device_ir"):
            pools[name] = []
            for line in open(c["list"]):
                if line.strip():
                    p, rt = (line.split() + ["nan"])[:2]
                    p = os.path.join(c["root"], p)
                    pools[name].append((p, float(rt), load_rir(p)))
        else:
            pools[name] = FilePool(c["list"], c["root"])
    return pools


def apply(x, cond, level, grid, pools, rng):
    """Apply one grid condition to x. Returns (y, realized values). `dar` needs stems and is handled in generate.py."""
    c = grid[cond]
    kind = c["kind"]
    if kind == "clean":
        return x, {}
    if kind in ("white", "pink"):
        return mix_at_snr(x, (white if kind == "white" else pink)(len(x), rng), float(level))
    if kind == "pool":
        seg, fi, off = pools[c["pool"]].segment(len(x), rng)
        y, info = mix_at_snr(x, seg, float(level))
        return y, dict(info, file=pools[c["pool"]].paths[fi], offset=off)
    if kind == "babble":
        seg, rec = babble(pools[c["pool"]], x, rng, c["talkers"], c["talker_snrs"])
        y, info = mix_at_snr(x, seg, float(level))
        return y, dict(info, **rec)
    if kind == "rir":
        path, rt60, h = pools["rir"][int(level)]
        return reverb(x, h), {"file": path, "rt60": rt60}
    if kind == "device_ir":
        path, _, h = pools["device_ir"][int(level)]
        return device_response(x, h), {"file": path}
    if kind == "clip":
        return clip_percent(x, float(level)), {}
    if kind == "drc":
        return drc(x, **c["presets"][level]), {}
    if kind == "mp3":
        y, lag = mp3_roundtrip(x, int(level), (c.get("encode_sr") or {}).get(int(level)))
        return y, {"lag_samples": lag}
    if kind == "lowpass":
        return lowpass_resample(x, int(level)), {}
    if kind == "highpass":
        return highpass_fir(x, float(level), 2 * float(level)), {}
    if kind == "chain":
        y, rec = x, {}
        for step_cond, step_level in c["presets"][level]:
            y, r = apply(y, step_cond, step_level, grid, pools, rng)
            rec.update({f"{step_cond}_{k}": v for k, v in r.items()})
        return peak_norm(y), rec
    raise ValueError(f"unknown kind: {kind}")
