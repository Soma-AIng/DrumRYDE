"""Build the MDB Drums accompaniment used by the drum-to-accompaniment ratio (dar) condition.

The accompaniment of a song is the sum of its non-drum MedleyDB stems, shifted onto the time axis of the drum_only
track that the annotations refer to. The shift per song (STEM_LAG) was measured by cross-correlating drum_only with the
drum stem and confirmed against the annotated onsets. A positive lag means the stems are late, so they are advanced.
Usage: python scripts/mdb_accompaniment.py --mdb "/path/to/MDB Drums" --out /path/to/mdb_accompaniment
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drumryde.degrade import SR, load_audio  # noqa: E402

STEM_LAG = {"MusicDelta_BebopJazz": -685, "MusicDelta_CoolJazz": -44, "MusicDelta_FreeJazz": -184,
            "MusicDelta_Shadows": 1, "MusicDelta_SwingJazz": 318}          # samples at 44.1 kHz, 0 for the other 18 songs


def build(mdb_root, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for song_dir in sorted(p for p in (Path(mdb_root) / "audio" / "multi-tracks").iterdir() if p.is_dir()):
        name = song_dir.name
        stems = (yaml.safe_load(open(next(song_dir.glob("*_METADATA.yaml")))).get("stems") or {})
        drum = load_audio(str(next((Path(mdb_root) / "audio" / "drum_only").glob(f"{name}_*"))))
        raw = None
        for r in sorted(next(song_dir.glob("*_RAW")).glob("*.wav")):
            y = load_audio(str(r))
            if len(y) == len(drum) and np.max(np.abs(y - drum)) < 1e-4:
                raw = r
                break
        if raw is None:
            raise RuntimeError(f"{name}: no raw track equals drum_only")
        acc_stems = [s for s in stems.values() if raw.name not in {r.get("filename") for r in (s.get("raw") or {}).values()}]
        if not acc_stems:
            raise RuntimeError(f"{name}: no accompaniment stems")
        stem_dir = next(song_dir.glob("*_STEMS"))
        acc = sum(load_audio(str(stem_dir / s["filename"])) for s in acc_stems)
        lag = STEM_LAG.get(name, 0)
        acc = acc[lag:] if lag > 0 else np.concatenate([np.zeros(-lag, dtype=np.float32), acc])
        acc = acc[: len(drum)]
        if len(acc) < len(drum):
            acc = np.pad(acc, (0, len(drum) - len(acc)))
        sf.write(str(out / f"{name}.wav"), acc, SR, subtype="FLOAT")
        print(name, f"stems={len(acc_stems)}", f"lag={lag}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.mdb, a.out)
