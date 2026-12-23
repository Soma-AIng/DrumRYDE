"""Prepare the three OpenAIR room impulse responses used for the reverberation condition.

Download the B-format files below from the OpenAIR archive (https://webfiles.york.ac.uk/OPENAIR/IRs/, CC BY 4.0) into one
directory. This script keeps the W channel, resamples it to 44.1 kHz, and writes <name>_w44.wav as listed in
lists/rir_openair.txt. The RT60 values in that list are T30 at the 1 kHz octave band of the W channel.
Usage: python scripts/prepare_openair.py --src <downloaded files> --out /path/to/openair_w44
"""
import argparse
import os

import numpy as np
import soundfile as sf
import soxr

SR = 44100
IRS = [  # (output name, file name, archive path), in level order: short, medium, long
    ("genesis6_snare", "snare_ir.wav", "genesis-6-studio-live-room-drum-set/b-format/snare_ir.wav"),
    ("jack_lyons_lp1", "rir_jack_lyons_lp1_96k.wav", "jack-lyons-concert-hall-university-york/b-format/rir_jack_lyons_lp1_96k.wav"),
    ("terrys_warehouse", "terrys_warehouse_b_format.wav", "terrys-factory-warehouse/b-format/terrys_warehouse_b_format.wav"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, fn, rel in IRS:
        src = os.path.join(a.src, fn)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{src} (download https://webfiles.york.ac.uk/OPENAIR/IRs/{rel})")
        h, sr = sf.read(src, dtype="float32", always_2d=True)
        w = h[:, 0]                                    # B-format (FuMa): W, X, Y, Z
        y = soxr.resample(w, sr, SR, quality="HQ").astype(np.float32) if sr != SR else w
        sf.write(os.path.join(a.out, f"{name}_w44.wav"), y, SR, subtype="FLOAT")
        print(name, f"{sr} Hz -> {SR} Hz", flush=True)


if __name__ == "__main__":
    main()
