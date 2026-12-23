"""Prepare the MMIP camera-1 recordings and their annotations.

For each of the 14 drum takes, the audio track of the camera-1 video is extracted to <out>/wav/<take>.wav, and the MIDI
notes are written to <out>/gt/<take>.txt ("seconds label") on the time axis of that audio. The time shift per take
(splits/mmip_eval.tsv, MIDI time -> camera-1 audio time) = MIDI-to-direct-signal delay (midi_delay_s: MIDI onsets vs the onset
envelope of the released module output Drums.wav, 10 ms grid) + camera-1-to-direct-signal delay (camera_lag_s: spectral-flux
cross-correlation of the two recordings, 2 ms with parabolic interpolation). No model output was used. Onsets at or after
the end of Drums.wav (studio_duration_s) are dropped.
Notes are mapped with the General MIDI drum convention (MMIP has no official note map); see NOTE_LABEL.
Usage: python scripts/prepare_mmip.py --midi <dir with 40.MID ...> --video <MMIP drums root> --out /path/to/mmip_cam1
       [--video-pattern "{take}/Cam_1.mp4"]
"""
import argparse
import glob
import os
import subprocess

import mido

SPLIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "mmip_eval.tsv")
SHIFT = {int(p[0]): tuple(map(float, p[1:])) for p in (l.split() for l in list(open(SPLIT))[1:])}   # take -> (midi delay, camera lag, studio duration)
TAKES = sorted(SHIFT)
NOTE_LABEL = {35: "BD", 36: "BD", 37: "SS", 38: "SD", 40: "SD", 41: "LT", 43: "LT", 45: "MT", 47: "MT", 48: "HT", 50: "HT",
              42: "CHH", 44: "PHH", 46: "OHH", 51: "RD", 59: "RD", 49: "CY", 52: "CY", 55: "CY", 57: "CY", 75: "CL"}


def midi_onsets(path):
    t, out = 0.0, []
    for msg in mido.MidiFile(path):     # absolute time in seconds, tempo changes applied
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in NOTE_LABEL:
            out.append((t, NOTE_LABEL[msg.note]))
    return out


def onsets(midi, take):
    """[(seconds on the camera-1 time axis, label)]. A shifted onset may fall before 0 (take 51); kept as in the benchmark."""
    delay, lag, dur = SHIFT[take]
    studio = sorted(set((round(t + delay, 4), lab) for t, lab in midi_onsets(midi)))
    return [(t + lag, lab) for t, lab in studio if t < dur]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--video-pattern", default="{take}/Cam_1.mp4", help="camera-1 video path under --video")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for d in ("wav", "gt"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    for take in TAKES:
        video = os.path.join(a.video, a.video_pattern.format(take=take))
        midis = glob.glob(os.path.join(a.midi, f"{take}.[Mm][Ii][Dd]"))
        for p, what in ((video, "camera-1 video"), (midis[0] if midis else None, "MIDI file")):
            if not p or not os.path.exists(p):
                raise FileNotFoundError(f"take {take}: {what} not found ({p or a.midi})")
        wav = os.path.join(a.out, "wav", f"{take}.wav")
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", wav], check=True)
        ev = onsets(midis[0], take)
        with open(os.path.join(a.out, "gt", f"{take}.txt"), "w") as f:
            f.writelines(f"{t:.6f} {lab}\n" for t, lab in ev)
        print(take, f"{len(ev)} onsets", f"shift {SHIFT[take][0] + SHIFT[take][1]:+.4f} s", flush=True)


if __name__ == "__main__":
    main()
