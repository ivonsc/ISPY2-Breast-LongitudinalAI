"""Tests for scripts/05b_crossfit_student.py: a tiny step-05 run, then cross-fitting on it (CPU)."""
import importlib.util
import json
import os

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

HERE = os.path.dirname(__file__)
_s = importlib.util.spec_from_file_location("step05b", os.path.join(HERE, "..", "scripts", "05b_crossfit_student.py"))
step05b = importlib.util.module_from_spec(_s)
_s.loader.exec_module(step05b)
_t = importlib.util.spec_from_file_location("t05", os.path.join(HERE, "test_train_student.py"))
t05 = importlib.util.module_from_spec(_t)
_t.loader.exec_module(t05)


def test_crossfit_is_out_of_fold(tmp_path):
    t05.make_fake_student_data(tmp_path)
    run05 = t05.run(tmp_path, "main")                               # lambdas 0, 0.5, 1; seeds 0, 1
    sel = json.loads((run05 / "config.json").read_text())["selected_lambda"]
    step05b.main(["--student-run", str(run05), "--folds", "2", "--seeds", "0", "--device", "cpu",
                  "--results", str(tmp_path / "res"), "--run-name", "cf"])
    out = tmp_path / "res" / "05b_crossfit_student" / "cf"
    o = pd.read_csv(out / "oof_train.csv")
    train = pd.read_csv(tmp_path / "cohort.csv").query("split == 'train'")
    assert set(o.lam) == {0.0, float(sel)}
    for _, g in o.groupby(["lam", "seed"]):
        assert sorted(g.pid) == sorted(train.pid)                   # every train patient exactly once
    assert o.groupby("pid").fold.nunique().max() == 1               # same folds for every lambda / seed
    assert o.p_student.between(0, 1).all()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["inherited"]["teacher_prior"] == "shift" and cfg["inherited"]["max_epochs"] == 3
    with pytest.raises(SystemExit, match="already exists"):
        step05b.main(["--student-run", str(run05), "--results", str(tmp_path / "res"), "--run-name", "cf"])
