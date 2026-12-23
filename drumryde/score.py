"""Official DrumRYDE scoring. Model independent.

Predictions: <pred>/<dataset>/<item>/<condition>_<level>.txt, same name as the audio file. One line per onset,
"seconds<TAB>class" with class in BD, SD, TT, HH, CY. Write an empty file if there is no onset.
The items to score are fixed by splits/ and the grid of --config, not by the files found: if a reference or prediction
file of a requested dataset is missing, no score is written.
Matching: per class, mir_eval.util.match_events with a 50 ms window. For AudioSet, references and predictions inside the
uncertain regions are removed first. F1 of a dataset and condition = micro F1 over its items and classes (TP, FP, FN summed).
Summary (per dataset, then the mean over the clean datasets and over the real datasets):
  clean       the recordings without added degradation
  synthetic   mean over the levels of each type within the augmentation ranges (main grid), then over the ten types
  near, far   the same over the levels beyond the ranges, for the nine types with at least two such levels (extended grid only)
Output (<out>/): per_item.csv (TP, FP, FN per item, condition, class), results.csv (per dataset and condition), summary.csv.
Usage (from the repository root):
  python -m drumryde.score --audio <rendered dir> --pred <prediction dir> --out <result dir> [--config configs/main.yaml] [--datasets enst ...]
"""
import argparse
import csv
import os

import mir_eval
import numpy as np

from . import ranges as R
from .datasets import CLASSES, CLEAN, REAL, REPO, names
from .generate import conditions, load_config

WINDOW_S = 0.05


def read_events(path):
    ev = {c: [] for c in CLASSES}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                if p[1] not in ev:
                    raise SystemExit(f"{path}: class {p[1]!r} is not one of {', '.join(CLASSES)}. No score written.")
                ev[p[1]].append(float(p[0]))
    return {c: np.asarray(sorted(v), dtype=float) for c, v in ev.items()}


def read_uncertain(path):
    return [tuple(map(float, l.split())) for l in open(path) if l.strip()] if os.path.exists(path) else []


def drop_uncertain(ev, regions):
    return {c: np.asarray([t for t in v if not any(a <= t <= b for a, b in regions)], dtype=float) for c, v in ev.items()}


def counts(gt, pred, window=WINDOW_S):
    out = {}
    for c in CLASSES:
        t, e = gt[c], pred[c]
        tp = len(mir_eval.util.match_events(t, e, window)) if len(t) and len(e) else 0
        out[c] = (tp, len(e) - tp, len(t) - tp)
    return out


def f1(tp, fp, fn):
    """Micro F1 from summed counts. 1 if there is neither a reference nor a prediction."""
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def name_of(cond, level):
    return cond if level is None else f"{cond}_{level}"


def expected(cfg, datasets):
    """[(dataset, item, condition name)] fixed by the splits and the grid."""
    return [(ds, it, name_of(c, l)) for ds in datasets for it in names(ds)
            for c, l in conditions(cfg["datasets"][ds], cfg["grid"], ds in CLEAN)]


def type_mean(F, ds, by_type):
    """Mean over the levels of each type, then over the types. None if a condition is missing."""
    per = []
    for conds in by_type.values():
        if any((ds, c) not in F for c in conds):
            return None
        per.append(np.mean([F[(ds, c)] for c in conds]))
    return float(np.mean(per))


def summarize(F, cfg, datasets):
    main = load_config(os.path.join(REPO, "configs", "main.yaml"))["grid"]
    within = {t: [name_of(t, l) for l in main[t]["levels"] if R.classify(name_of(t, l)) == "within"] for t in R.TYPES}
    part = {k: {t: [name_of(t, l) for l in cfg["grid"][t]["levels"] if R.classify(name_of(t, l), cfg["grid"][t]["levels"]) == k]
                for t in R.BEYOND_TYPES} for k in ("near", "far")}
    extended = all(conds for k in part for conds in part[k].values())      # every type has near and far levels
    rows = []
    for ds in datasets:
        row = {"dataset": ds, "clean": F.get((ds, "clean")), "synthetic": type_mean(F, ds, within)}
        for k in part:
            row[k] = type_mean(F, ds, part[k]) if extended else None
        rows.append(row)
    for label, group in (("clean datasets (mean)", CLEAN), ("real datasets (mean)", REAL)):
        sub = [r for r in rows if r["dataset"] in group]
        if len(sub) == len(group):
            rows.append({"dataset": label, **{k: (None if any(r[k] is None for r in sub) else float(np.mean([r[k] for r in sub])))
                                              for k in ("clean", "synthetic", "near", "far")}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    ap.add_argument("--datasets", nargs="+", help="default: all datasets in the config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    datasets = a.datasets or list(cfg["datasets"])
    todo = expected(cfg, datasets)
    need = {os.path.join(a.audio, ds, it, "gt.txt") for ds, it, _ in todo} | {os.path.join(a.pred, ds, it, c + ".txt") for ds, it, c in todo}
    need |= {os.path.join(a.audio, ds, it, "uncertain.txt") for ds, it, _ in todo if ds == "audioset"}   # an empty file means no region
    missing = sorted(p for p in need if not os.path.exists(p))
    if missing:
        raise SystemExit(f"{len(missing)} of {len(need)} required files are missing, e.g. {missing[:3]}. No score written.")

    rows, tot, gts = [], {}, {}
    for ds, it, c in todo:
        if (ds, it) not in gts:
            d = os.path.join(a.audio, ds, it)
            unc = read_uncertain(os.path.join(d, "uncertain.txt"))
            gts[(ds, it)] = (drop_uncertain(read_events(os.path.join(d, "gt.txt")), unc), unc)
        gt, unc = gts[(ds, it)]
        n = counts(gt, drop_uncertain(read_events(os.path.join(a.pred, ds, it, c + ".txt")), unc))
        rows.append({"dataset": ds, "item": it, "condition": c, **{f"{cl}_{k}": v for cl in CLASSES for k, v in zip(("tp", "fp", "fn"), n[cl])}})
        tot[(ds, c)] = tot.get((ds, c), 0) + np.array([n[cl] for cl in CLASSES])        # (class, 3)
    os.makedirs(a.out, exist_ok=True)

    def write(name, data):
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)

    write("per_item.csv", rows)
    F = {k: 100 * f1(*v.sum(0)) for k, v in tot.items()}
    write("results.csv", [{"dataset": ds, "condition": c, "range": R.classify(c, cfg["grid"][R.parse(c)[0]].get("levels")), "n_items": len(names(ds)),
                           "F1": round(F[(ds, c)], 4), "tp": int(v[:, 0].sum()), "fp": int(v[:, 1].sum()), "fn": int(v[:, 2].sum()),
                           **{f"F1_{cl}": round(100 * f1(*v[i]), 4) for i, cl in enumerate(CLASSES)}} for (ds, c), v in tot.items()])
    summary = summarize(F, cfg, datasets)
    write("summary.csv", [{k: (v if k == "dataset" or v is None else round(v, 4)) for k, v in r.items()} for r in summary])
    print(f"scored {len(rows)} files ({os.path.basename(a.config)}; datasets: {', '.join(datasets)})")
    for r in summary:
        print(f"{r['dataset']:24s}" + "".join(f"  {k} {'-' if r[k] is None else format(r[k], '.1f'):>5s}" for k in ("clean", "synthetic", "near", "far")))


if __name__ == "__main__":
    main()
