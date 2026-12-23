"""Render the degraded audio. Model independent: render once, and every model is evaluated on the same files.

Output (<out>/<dataset>/<item>/):
  <condition>_<level>.flac   mono, 44.1 kHz, 24 bit (clean.flac for clean)
  gt.txt                     five-class annotation, "seconds<TAB>class"
  uncertain.txt              AudioSet only: regions excluded from scoring, "start<TAB>end" in seconds
  conditions.csv             conditions and realized values (noise file, offset, gain, RIR, MP3 delay). An item with this file is done.
Usage (from the repository root): python -m drumryde.generate --config configs/main.yaml --out <dir> [--datasets enst mdb ...] [--workers 8]
"""
import argparse
import csv
import os
import zlib
from multiprocessing import get_context

import numpy as np
import soundfile as sf
import yaml

from . import datasets as D
from . import degrade as G

_P = {}


def conditions(ds_cfg, grid, has_stems):
    names = [c for c in grid if not grid[c].get("helper")] if ds_cfg.get("conds", "all") == "all" else ds_cfg["conds"]
    return [(c, l) for c in names if grid[c]["kind"] != "dar" or has_stems for l in grid[c].get("levels", [None])]


def seed_of(seed, dataset, track, cond, level):
    """Seed of the realized values. It depends on the condition name and level value only, so adding or removing levels
    does not change any other cell."""
    return [seed] + [zlib.crc32(s.encode()) for s in (f"{dataset}/{track}", cond, str(level))]


def check_config(out, cfg, run_ds):
    """Resuming in the same --out directory requires the same seed, grid, pools, and dataset settings."""
    used = os.path.join(out, "bench_used.yaml")
    old = yaml.safe_load(open(used)) if os.path.exists(used) else {"datasets": {}}
    diff = [k for k in ("seed", "grid", "pools") if k in old and old[k] != cfg.get(k)]
    diff += [f"datasets.{ds}" for ds in run_ds if ds in old["datasets"] and old["datasets"][ds] != cfg["datasets"][ds]]
    if diff:
        raise SystemExit(f"settings differ from {used}: {diff}. Use a new --out directory.")
    return dict(cfg, datasets=dict(old["datasets"], **{ds: cfg["datasets"][ds] for ds in run_ds}))


def _init(cfg):
    os.environ["OMP_NUM_THREADS"] = "1"
    _P["cfg"], _P["pools"] = cfg, G.load_pools(cfg.get("pools"))


def _track(args):
    it, out = args
    cfg, pools = _P["cfg"], _P["pools"]
    grid, ds_cfg = cfg["grid"], cfg["datasets"][it.dataset]
    for p in pools.values():                       # free the noise-file cache per track
        if isinstance(p, G.FilePool):
            p.cache.clear()
    d = os.path.join(out, it.dataset, it.name)
    os.makedirs(d, exist_ok=True)
    base = G.load_audio(it.mix)
    rows = []
    for cond, level in conditions(ds_cfg, grid, bool(it.drums and it.acc)):
        rng = np.random.default_rng(seed_of(cfg["seed"], it.dataset, it.name, cond, level))
        if grid[cond]["kind"] == "dar":            # drum-to-accompaniment ratio: remix the stems fitted to the mix length
            y, rec = G.dar_mix(G.load_audio(it.drums), G.load_audio(it.acc), level, len(base))
        else:
            y, rec = G.apply(base, cond, level, grid, pools, rng)
        if len(y) != len(base):
            raise RuntimeError(f"length changed: {it.name} {cond} {level}")
        name = (cond if level is None else f"{cond}_{level}") + ".flac"
        sf.write(os.path.join(d, name), y, G.SR, subtype="PCM_24")
        rows.append(dict({"dataset": it.dataset, "song": it.name, "cond": cond, "level": "" if level is None else level,
                          "family": grid[cond]["family"], "audio": name}, **rec))
    with open(os.path.join(d, "gt.txt"), "w") as f:
        for t, c in sorted((t, c) for c, ts in D.read_gt(it).items() for t in ts):
            f.write(f"{t:.6f}\t{c}\n")
    if it.dataset == "audioset":
        with open(os.path.join(d, "uncertain.txt"), "w") as f:
            f.writelines(f"{a:.3f}\t{b:.3f}\n" for a, b in D.read_uncertain(it))
    keys = list(rows[0]) + sorted({k for r in rows for k in r} - set(rows[0]))
    tmp = os.path.join(d, "conditions.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, os.path.join(d, "conditions.csv"))
    return it.dataset, it.name, len(rows)


def load_config(path):
    """Read a config. `extends: <file>` takes everything from that file (path relative to this one) and replaces only the
    keys under `grid_override` (per condition, e.g. levels or presets). Used for the extended grid (configs/extended.yaml),
    which shares the seed, materials, and degradation definitions of the main grid and differs only in levels."""
    cfg = yaml.safe_load(open(path))
    if "extends" not in cfg:
        return cfg
    base = load_config(os.path.join(os.path.dirname(os.path.abspath(path)), cfg["extends"]))
    for cond, over in (cfg.get("grid_override") or {}).items():
        if cond not in base["grid"]:
            raise SystemExit(f"grid_override: unknown condition {cond}")
        base["grid"][cond] = dict(base["grid"][cond], **over)
    for k in ("datasets", "pools", "seed"):
        if k in cfg:
            raise SystemExit(f"{path}: {k} must come from {cfg['extends']}")
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(D.REPO, "configs", "main.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", help="default: all datasets in the config")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    run_ds = a.datasets or list(cfg["datasets"])
    used = check_config(a.out, cfg, run_ds)
    tasks = []
    for ds in run_ds:
        its = D.items(ds, cfg["datasets"][ds])
        todo = [it for it in its if not os.path.exists(os.path.join(a.out, ds, it.name, "conditions.csv"))]
        print(f"{ds}: {len(its)} items, {len(todo)} to render", flush=True)
        tasks += [(it, a.out) for it in todo]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bench_used.yaml"), "w") as f:
        yaml.safe_dump(used, f, sort_keys=False)
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for k, (ds, name, n) in enumerate(pool.imap_unordered(_track, tasks)):
            print(f"[{k + 1}/{len(tasks)}] {ds} {name} ({n} conditions)", flush=True)


if __name__ == "__main__":
    main()
