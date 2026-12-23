"""Severity ranges of the evaluation conditions, relative to the DrumRYDE augmentation ranges used in the paper.

within = not more severe than the most severe augmentation level. Levels beyond it are ordered by severity and split into
two halves, near and far; with an odd number of levels the middle one belongs to near. Accompaniment (dar) and the
composite condition (chain) are not classified.
Augmentation ranges: additive noise SNR 0 to 24 dB, clipping up to 10 %, compression presets phone and strong,
MP3 128, 64, 32 kb/s, low-pass round-trip rate 16000 and 8000 Hz, high-pass stop edge 200 Hz, reverberation RT60 up to 1.454 s.
"""
ADDITIVE = ("white", "pink", "musan", "babblek")
TYPES = ADDITIVE + ("rir", "clip", "drc", "mp3", "lp", "hp")      # the ten types averaged in the Synthetic scores
RIR_RT60 = {0: 0.199, 1: 1.787, 2: 10.465}                         # lists/rir_openair.txt
DRC_ORDER = ("phone", "strong", "limit")
BEYOND_TYPES = tuple(t for t in TYPES if t != "drc")              # types with at least two levels beyond the ranges (near, far)
# (type) -> severity (larger = more severe) and the most severe augmentation level on that scale
_SEVERITY = {**{t: (lambda v: -float(v), 0.0) for t in ADDITIVE},
             "rir": (lambda v: RIR_RT60[int(v)], 1.454), "clip": (float, 10.0), "drc": (lambda v: DRC_ORDER.index(v), 1),
             "mp3": (lambda v: -float(v), -32.0), "lp": (lambda v: -float(v), -8000.0), "hp": (float, 200.0)}


def parse(cond):
    """'white_-6' -> ('white', '-6'); 'clean' -> ('clean', None)."""
    t, _, level = cond.partition("_")
    return t, (level or None)


def classify(cond, levels=None):
    """'clean', 'within', 'beyond', or None (dar, chain). With `levels` (all levels of the type in the grid), a beyond
    condition is returned as 'near' or 'far'."""
    t, level = parse(cond)
    if t == "clean":
        return "clean"
    if t not in _SEVERITY:
        return None
    sev, limit = _SEVERITY[t]
    if sev(level) <= limit:
        return "within"
    if levels is None:
        return "beyond"
    beyond = sorted((sev(str(v)) for v in levels if sev(str(v)) > limit))
    return "near" if beyond.index(sev(level)) < (len(beyond) + 1) // 2 else "far"
