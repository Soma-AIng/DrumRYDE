"""Write metadata/items.jsonl: one record per evaluation item (recording x condition), from splits/ and configs/.

The main grid covers all five datasets; the extended grid adds its extra levels for the clean datasets only, as in the paper.
Usage (from the repository root): python scripts/build_metadata.py
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from drumryde import ranges as R  # noqa: E402
from drumryde.datasets import CLEAN, REAL, names  # noqa: E402
from drumryde.generate import conditions, load_config  # noqa: E402
from drumryde.score import name_of  # noqa: E402

# condition -> (type, category, unit, value shown in the paper for a level)
RT60 = [float(l.split("\t")[1]) for l in open(os.path.join(REPO, "lists", "rir_openair.txt")).read().splitlines()]
TYPE = {"white": ("white_noise", "additive", "dB SNR", float), "pink": ("pink_noise", "additive", "dB SNR", float),
        "musan": ("environmental_sound", "additive", "dB SNR", float), "babblek": ("interfering_speech", "additive", "dB SNR", float),
        "rir": ("reverberation", "convolutive", "s RT60", lambda v: RT60[v]), "lp": ("low_pass", "convolutive", "Hz cutoff", lambda v: v / 2),
        "hp": ("high_pass", "convolutive", "Hz stop-band edge", float), "clip": ("clipping", "nonlinear", "% clipped samples", float),
        "drc": ("dynamic_range_compression", "nonlinear", "ratio", {"phone": "2:1", "strong": "10:1", "limit": "inf:1"}.get),
        "mp3": ("lossy_codec_mp3", "nonlinear", "kb/s", float),
        "dar": ("accompaniment", "musical_context", "dB DAR", lambda v: "drums only" if v == "only" else float(v)),
        "chain": ("composite", "composite", "preset", str)}


def records(cfg, datasets, grid_name, skip=()):
    for ds in datasets:
        channel = {}
        if ds == "audioset":
            rows = [l.split("\t") for l in open(os.path.join(REPO, "splits", "audioset_eval.tsv")).read().splitlines()[1:]]
            channel = {r[0]: r[1] for r in rows}
        for it in names(ds):
            for c, l in conditions(cfg["datasets"][ds], cfg["grid"], ds in CLEAN):
                name = name_of(c, l)
                if (ds, it, name) in skip:
                    continue
                rec = {"id": f"{ds}/{it}/{name}", "dataset": ds, "item": it, "source_domain": "clean" if ds in CLEAN else "real",
                       "degradation": None, "base_id": None, "range": None, "grid": grid_name, "audio": f"{ds}/{it}/{name}.flac"}
                if c != "clean":
                    t, cat, unit, value = TYPE[c]
                    rec["degradation"] = {"type": t, "category": cat, "condition": name, "value": value(l), "unit": unit}
                    rec["base_id"] = f"{ds}/{it}/clean"
                    rec["range"] = R.classify(name, cfg["grid"][c]["levels"])
                if channel:
                    rec["channel"] = channel[it]
                yield rec


def main():
    main_cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    ext_cfg = load_config(os.path.join(REPO, "configs", "extended.yaml"))
    recs = list(records(main_cfg, CLEAN + REAL, "main"))
    seen = {(r["dataset"], r["item"], r["id"].rsplit("/", 1)[1]) for r in recs}
    recs += list(records(ext_cfg, CLEAN, "extended", skip=seen))
    with open(os.path.join(REPO, "metadata", "items.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    n = lambda **kw: sum(all(r[k] == v for k, v in kw.items()) for r in recs)
    print(f"{len(recs)} items: main {n(grid='main')} (clean recordings {n(grid='main', source_domain='clean')}, "
          f"real recordings {n(grid='main', source_domain='real')}), extended {n(grid='extended')}")


if __name__ == "__main__":
    main()
