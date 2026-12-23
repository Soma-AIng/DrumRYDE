"""Scoring rules on a small example. Run from the repository root: python -m pytest tests"""
import numpy as np

from drumryde import ranges as R
from drumryde.score import counts, drop_uncertain, f1

EMPTY = {c: np.array([]) for c in ("BD", "SD", "TT", "HH", "CY")}


def test_tolerance_and_counts():
    gt = dict(EMPTY, BD=np.array([1.0, 2.0]), SD=np.array([1.5]))
    pred = dict(EMPTY, BD=np.array([1.04, 2.06]), HH=np.array([0.5]))
    n = counts(gt, pred)
    assert n["BD"] == (1, 1, 1) and n["SD"] == (0, 0, 1) and n["HH"] == (0, 1, 0)
    assert f1(1, 2, 2) == 2 / 6


def test_uncertain_regions_remove_references_and_predictions():
    regions = [(3.0, 4.0)]
    gt = drop_uncertain(dict(EMPTY, SD=np.array([2.0, 3.5])), regions)
    pred = drop_uncertain(dict(EMPTY, SD=np.array([2.0, 3.2, 3.9])), regions)
    assert counts(gt, pred)["SD"] == (1, 0, 0)


def test_ranges():
    assert R.classify("white_6") == "within" and R.classify("rir_1") == "beyond" and R.classify("dar_0") is None
    levels = [24, 12, 6, -6, -12, -18, -24, -30]
    assert [R.classify(f"pink_{v}", levels) for v in levels] == ["within"] * 3 + ["near"] * 3 + ["far"] * 2


def test_audioset_requires_uncertain_file(tmp_path):
    """A missing uncertain.txt must stop scoring instead of scoring without the exclusion."""
    import subprocess, sys
    from drumryde.datasets import names
    from drumryde.generate import load_config
    from drumryde.score import expected, REPO
    import os
    cfg = load_config(os.path.join(REPO, "configs", "main.yaml"))
    audio, pred = tmp_path / "a", tmp_path / "p"
    for ds, it, c in expected(cfg, ["audioset"]):
        (audio / ds / it).mkdir(parents=True, exist_ok=True); (pred / ds / it).mkdir(parents=True, exist_ok=True)
        (audio / ds / it / "gt.txt").write_text("1.000000\tBD\n"); (pred / ds / it / f"{c}.txt").write_text("1.0\tBD\n")
    r = subprocess.run([sys.executable, "-m", "drumryde.score", "--audio", str(audio), "--pred", str(pred), "--out", str(tmp_path / "o"),
                        "--datasets", "audioset"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "uncertain.txt" in r.stderr and not (tmp_path / "o").exists()
    for it in names("audioset"):
        (audio / "audioset" / it / "uncertain.txt").write_text("")
    r = subprocess.run([sys.executable, "-m", "drumryde.score", "--audio", str(audio), "--pred", str(pred), "--out", str(tmp_path / "o"),
                        "--datasets", "audioset"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_unknown_class_names_the_file(tmp_path):
    from drumryde.score import read_events
    f = tmp_path / "x.txt"; f.write_text("1.0\tKD\n")
    try:
        read_events(str(f)); assert False
    except SystemExit as e:
        assert "x.txt" in str(e) and "KD" in str(e)
