"""Evaluation items and annotations of the source datasets.

One item = Item(dataset, name, mix, ann, drums, acc). `mix` is the full mix with accompaniment (the recording itself
for datasets without stems). `drums` and `acc` are stems, or None.
The evaluation items are fixed by splits/: clean_eval.tsv (ENST-Drums, MDB Drums, STAR-Drums), mmip_eval.tsv, and
audioset_eval.tsv. Annotations are read as five classes {"BD": [seconds, ...], ...} using labelmap.json. Source labels
without a mapping are skipped for ENST, MDB, and STAR (e.g. ENST sweeps) and raise an error for MMIP and AudioSet.
"""
import json
import os
from dataclasses import dataclass
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LM = json.load(open(os.path.join(HERE, "labelmap.json")))
CLASSES = LM["classes"]
CLEAN, REAL = ("enst", "mdb", "star_test"), ("audioset", "mmip_cam1")
NOT_SCORED = ("OTHER", "UNK")       # AudioSet annotation: other percussion, unidentified hit


@dataclass
class Item:
    dataset: str
    name: str
    mix: str
    ann: str
    drums: Optional[str] = None
    acc: Optional[str] = None


def _must(*paths):
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)


def names(dataset):
    """Evaluation item names of a dataset, in the order of the split file."""
    if dataset in CLEAN:
        rows = [l.split("\t") for l in open(os.path.join(REPO, "splits", "clean_eval.tsv")).read().splitlines()[1:]]
        return [t for d, t in rows if d == dataset]
    if dataset in REAL:
        f = {"audioset": "audioset_eval.tsv", "mmip_cam1": "mmip_eval.tsv"}[dataset]
        return [l.split("\t")[0] for l in open(os.path.join(REPO, "splits", f)).read().splitlines()[1:]]
    raise ValueError(f"unknown dataset: {dataset}")


def items(dataset, cfg):
    """configs/main.yaml `datasets.<dataset>` -> [Item]."""
    root, out = cfg["root"], []
    for name in names(dataset):
        if dataset == "enst":                  # drummer 3 minus-one tracks. mix = dtm_survey, drums = wet_mix
            d = os.path.join(root, "drummer_3")
            it = Item("enst", name, os.path.join(d, "audio", "dtm_survey", name + ".wav"), os.path.join(d, "annotation", name + ".txt"),
                      os.path.join(d, "audio", "wet_mix", name + ".wav"), os.path.join(d, "audio", "accompaniment", name + ".wav"))
        elif dataset == "mdb":                 # accompaniment = sum of non-drum stems (scripts/mdb_accompaniment.py)
            it = Item("mdb", name, os.path.join(root, "audio", "full_mix", name + "_MIX.wav"),
                      os.path.join(root, "annotations", "subclass", name + "_subclass.txt"),
                      os.path.join(root, "audio", "drum_only", name + "_Drum.wav"), os.path.join(cfg["acc_dir"], name + ".wav"))
        elif dataset == "star_test":           # released test split. mix = audio/mix, drums = re_synthesized_drum, acc = non_drum
            base = os.path.join(root, "test")
            sid, kit = name.split("_mix_")
            it = Item(dataset, name, os.path.join(base, "audio", "mix", name + ".flac"), os.path.join(base, "annotation", name + ".txt"),
                      os.path.join(base, "audio", "re_synthesized_drum", f"{sid}_re_synth_drum_{kit}.flac"),
                      os.path.join(base, "audio", "non_drum", f"{sid}_non_drum.flac"))
        elif dataset == "audioset":            # recordings as is: <root>/wav/<clip_id>.wav. Annotations are in this repository
            it = Item(dataset, name, os.path.join(root, "wav", name + ".wav"),
                      os.path.join(REPO, "annotations", "audioset_main", name + ".tsv"))
        else:                                  # mmip_cam1: <root>/wav/<take>.wav, <root>/gt/<take>.txt (scripts/prepare_mmip.py)
            it = Item(dataset, name, os.path.join(root, "wav", name + ".wav"), os.path.join(root, "gt", name + ".txt"))
        _must(*(p for p in (it.mix, it.ann, it.drums, it.acc) if p))
        out.append(it)
    return out


def read_annotation(path):
    """AudioSet annotation file (annotations/README.md) -> ([(seconds, label)], [(start, end)] uncertain regions)."""
    onsets, uncertain = [], []
    for line in open(path, encoding="utf-8").read().splitlines():
        p = line.split("\t")
        if not line.strip() or line.startswith("#"):
            continue
        if p[0] == "U":
            uncertain.append((float(p[1]), float(p[2])))
        else:
            onsets.append((float(p[0]), p[1]))
    return onsets, uncertain


def read_gt(it):
    """Five-class onsets {"BD": [...], ...}, sorted. Duplicate onsets of one class at the same time are merged (as in ADTOF)."""
    kind = it.dataset.split("_")[0]
    gt = {c: set() for c in CLASSES}
    if kind == "audioset":                     # annotated directly in the five classes
        table, strict = {c: c for c in CLASSES}, True
        rows = [(t, lab) for t, lab in read_annotation(it.ann)[0] if lab not in NOT_SCORED]
    else:
        table, strict = LM["labels"][kind], kind == "mmip"
        rows = [(float(p[0]), p[1]) for p in (line.split() for line in open(it.ann, encoding="utf-8-sig")) if len(p) >= 2]
    for t, lab in rows:
        if lab not in table:
            if strict:
                raise KeyError(f"no mapping for label {lab} ({it.ann})")
            continue
        if table[lab] is not None:
            gt[table[lab]].add(t)
    return {c: sorted(v) for c, v in gt.items()}


def read_uncertain(it):
    """Uncertain regions [(start, end)] in seconds. Only the AudioSet annotations have them."""
    return read_annotation(it.ann)[1] if it.dataset == "audioset" else []
