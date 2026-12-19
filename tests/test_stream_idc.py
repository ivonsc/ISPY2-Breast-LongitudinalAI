"""Tests for scripts/00c_stream_idc.py on the fake IDC tree (local copy instead of IDC download)."""
import importlib.util
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import make_fake_idc  # noqa: E402


def _load(name, script):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", "scripts", script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


step00c = _load("step00c", "00c_stream_idc.py")
step02c = _load("step02c", "02c_tensors_breastdcedl.py")

VISITS = ["T0", "T1", "T2", "T3"]


@pytest.fixture(scope="module")
def fake_src(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("fake_idc"))
    make_fake_idc.main(root)
    return root


def _args(src, tmp, run="r", *extra):
    return ["--local-source", src, "--out", str(tmp / "tens"), "--dicom-dir", str(tmp / "dicom"),
            "--meta", os.path.join(src, "fake_meta.csv"), "--batch-size", "1", "--workers", "1",
            "--results", str(tmp / "res"), "--run-name", run, "--visits", *VISITS, "--include-unlabelled",
            "--validate-t0", "0", *extra]


def _listdir(p):
    """Visible entries (the marker and lock files of --dicom-dir are hidden)."""
    return sorted(e for e in os.listdir(p) if not e.startswith(".")) if os.path.isdir(p) else []


def test_stream_resume_and_cleanup(fake_src, tmp_path):
    s = step00c.main(_args(fake_src, tmp_path, "first"))
    assert s["patients_in_manifest"] == 2 and s["patients_complete"] == 2
    assert s["processed_this_run_ok"] == 2 and s["failed_total"] == 0 and s["tensors_ok"] == 8
    assert s["slice_rule_counts"]["T0"] == {"mask_midpoint": 2, "max_area": 0, "voi_fallback": 0}
    assert s["slice_rule_counts"]["T3"]["voi_fallback"] == 1
    assert _listdir(tmp_path / "dicom") == []                      # DICOM deleted after each batch
    for pid in ["FAKE-0", "FAKE-1"]:
        for v in VISITS:
            assert (tmp_path / "tens" / f"{pid}_{v}.npy").exists()
    run = tmp_path / "res" / "00c_stream_idc" / "first"
    assert {"config.json", "stream.log", "batches.csv", "summary.json"} <= set(os.listdir(run))
    b = pd.read_csv(run / "batches.csv")
    assert len(b) == 2 and (b.dicom_gb_after_delete == 0).all() and (b.dicom_gb_on_disk > 0).all()

    # resume: nothing to do
    s2 = step00c.main(_args(fake_src, tmp_path, "second"))
    assert s2["processed_this_run_ok"] == 0 and s2["patients_complete"] == 2
    assert not (tmp_path / "res" / "00c_stream_idc" / "second" / "batches.csv").exists()

    # one tensor lost -> only that patient (and only that visit) is processed again
    os.remove(tmp_path / "tens" / "FAKE-1_T2.npy")
    before = os.path.getmtime(tmp_path / "tens" / "FAKE-1_T0.npy")
    s3 = step00c.main(_args(fake_src, tmp_path, "third"))
    assert s3["processed_this_run_ok"] == 1 and s3["patients_complete"] == 2
    assert (tmp_path / "tens" / "FAKE-1_T2.npy").exists()
    assert os.path.getmtime(tmp_path / "tens" / "FAKE-1_T0.npy") == before
    idx = pd.read_csv(tmp_path / "tens" / "tensors_index.csv")
    assert len(idx) == 8 and (idx.status == "ok").all()


def test_failed_patient_logged_skipped_and_retried(fake_src, tmp_path):
    """A step-02 error (unreadable mask) marks the patient failed; the others go on."""
    src = str(tmp_path / "src")
    shutil.copytree(fake_src, src)
    m = pd.read_csv(os.path.join(src, "manifest.csv"))
    r = m[(m.PatientID == "FAKE-0") & (m.visit == "T1") & (m.series_type == "mask")].iloc[0]
    seg = os.path.join(step00c.series_dir(src, r.to_dict()), "seg.dcm")
    good = open(seg, "rb").read()
    open(seg, "wb").write(b"not a dicom")
    s = step00c.main(_args(src, tmp_path, "a"))
    assert s["patients_complete"] == 1 and s["failed_pids"] == ["FAKE-0"] and s["pending"] == 0
    f = pd.read_csv(tmp_path / "tens" / "stream_failed.csv")
    assert list(f.pid) == ["FAKE-0"] and f.missing_visits[0] == "T1" and "T1 error" in f.reason[0]
    assert (tmp_path / "tens" / "FAKE-0_T0.npy").exists()          # its other visits are kept
    assert _listdir(tmp_path / "dicom") == []                      # deleted also on failure

    s = step00c.main(_args(src, tmp_path, "b"))                     # skipped by default
    assert s["processed_this_run_ok"] == 0 and s["failed_this_run"] == 0 and s["failed_total"] == 1

    open(seg, "wb").write(good)
    s = step00c.main(_args(src, tmp_path, "c", "--retry-failed"))
    assert s["processed_this_run_ok"] == 1 and s["failed_total"] == 0 and s["patients_complete"] == 2
    assert "FAKE-0" not in set(pd.read_csv(tmp_path / "tens" / "stream_failed.csv").pid)


def _fake_idc(monkeypatch, src, fetch):
    """Use the real download path (no --local-source) with `fetch(need, dest)` instead of IDC."""
    m = pd.read_csv(os.path.join(src, "manifest.csv"))
    monkeypatch.setattr(step00c, "get_client", lambda: None)
    monkeypatch.setattr(step00c, "build_manifest", lambda c, visits, pids=None: m[m.visit.isin(visits)])
    monkeypatch.setattr(step00c, "download", lambda c, need, out, progress: fetch(need, out))
    monkeypatch.setattr(step00c, "RETRY_WAITS", (0, 0))


def test_network_outage_leaves_patients_pending(fake_src, tmp_path, monkeypatch):
    """idc-index does not raise when s5cmd fails: nothing on disk must mean pending, never failed."""
    args = _args(fake_src, tmp_path, "n")[2:]                       # without --local-source
    calls = []
    _fake_idc(monkeypatch, fake_src, lambda need, out: calls.append(len(need)))
    monkeypatch.setattr(step00c, "MAX_BAD_BATCHES", 1)
    s = step00c.main(args)
    assert len(calls) == 3                                         # 1 batch x 3 attempts, then STOP
    assert s["pending"] == 2 and s["failed_total"] == 0
    assert not (tmp_path / "tens" / "stream_failed.csv").exists()
    _fake_idc(monkeypatch, fake_src, lambda need, out: step00c.fetch_local(need, fake_src, out))
    s = step00c.main(args)                                         # network back, same command
    assert s["patients_complete"] == 2 and s["pending"] == 0


def test_only_missing_series_are_downloaded_again(fake_src, tmp_path, monkeypatch):
    calls = []

    def flaky(need, out):
        calls.append(len(need))
        step00c.fetch_local(need.iloc[:-1] if len(calls) == 1 else need, fake_src, out)
    _fake_idc(monkeypatch, fake_src, flaky)
    s = step00c.main(_args(fake_src, tmp_path, "f", "--limit", "1")[2:])
    assert calls == [8, 1] and s["patients_complete"] == 1


def test_disk_errors_leave_patients_pending(fake_src, tmp_path, monkeypatch):
    def full(*a, **k):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr("ispy2pcr.data.precompute.np.save", full)
    s = step00c.main(_args(fake_src, tmp_path, "q"))
    assert s["pending"] == 2 and s["failed_total"] == 0


def test_refuses_mixed_settings_and_unsafe_dirs(fake_src, tmp_path):
    step00c.main(_args(fake_src, tmp_path, "a", "--limit", "1"))
    cfg = json.load(open(tmp_path / "tens" / "stream_config.json"))
    assert cfg["min_ftv_ml"] == 0.5 and cfg["k"] == 3
    with pytest.raises(SystemExit, match="settings differ"):
        step00c.main(_args(fake_src, tmp_path, "b", "--min-ftv-ml", "1.0"))
    bad = _args(fake_src, tmp_path, "c")
    bad[bad.index("--dicom-dir") + 1] = str(tmp_path / "tens")
    with pytest.raises(SystemExit, match="overlaps"):
        step00c.main(bad)


def test_limit(fake_src, tmp_path):
    s = step00c.main(_args(fake_src, tmp_path, "l", "--limit", "1"))
    assert s["patients_in_manifest"] == 1 and s["patients_complete"] == 1
    assert sorted(pd.read_csv(tmp_path / "tens" / "idc_manifest.csv").PatientID.unique()) == ["FAKE-0"]


def test_partial_series_is_not_accepted(fake_src, tmp_path):
    """A DCE series with fewer files than instanceCount (interrupted download) -> no tensor, pending."""
    src = str(tmp_path / "src")
    shutil.copytree(fake_src, src)
    m = pd.read_csv(os.path.join(src, "manifest.csv"))
    r = m[(m.PatientID == "FAKE-1") & (m.visit == "T2") & (m.series_type == "dce")].iloc[0]
    d = step00c.series_dir(src, r.to_dict())
    os.remove(os.path.join(d, sorted(os.listdir(d))[0]))
    s = step00c.main(_args(src, tmp_path, "p"))
    assert s["pending"] == 1 and s["failed_total"] == 0 and s["patients_complete"] == 1
    assert "FAKE-1: T2 dce not downloaded" in \
        (tmp_path / "res" / "00c_stream_idc" / "p" / "stream.log").read_text()
    assert not (tmp_path / "tens" / "FAKE-1_T2.npy").exists()


def test_leftover_dicom_removed_at_start(fake_src, tmp_path):
    left = tmp_path / "dicom" / "OLD-PATIENT" / "x"
    left.mkdir(parents=True)
    (tmp_path / "dicom" / step00c.DICOM_MARKER).write_text("")    # folder created by a previous run
    (left / "a.dcm").write_text("x")
    step00c.main(_args(fake_src, tmp_path, "l", "--limit", "1"))
    assert _listdir(tmp_path / "dicom") == []
    assert (tmp_path / "res" / "00c_stream_idc" / "l" / "visit_coverage.csv").exists()


def test_visit_coverage_reports_missing_visits(tmp_path):
    """Visits absent from IDC, or with only one of DCE/mask, are listed for every metadata patient."""
    meta = tmp_path / "meta.csv"
    pd.DataFrame(dict(pid=["ISPY2-1", "ISPY2-2", "ISPY2-3"], test=[0, 0, 1])).to_csv(meta, index=False)
    rows = [("ISPY2-1", v, t) for v in VISITS for t in ("dce", "mask")]
    rows += [("ISPY2-2", "T0", "dce"), ("ISPY2-2", "T0", "mask"), ("ISPY2-2", "T1", "dce")]   # T1 without mask
    manifest = pd.DataFrame(rows, columns=["PatientID", "visit", "series_type"])
    msgs = []
    step00c.coverage_report(step00c.required_visits(manifest), str(meta), VISITS, str(tmp_path), msgs.append)
    c = pd.read_csv(tmp_path / "visit_coverage.csv", keep_default_na=False).set_index("pid")
    assert c.missing_visits.to_dict() == {"ISPY2-1": "", "ISPY2-2": "T1 T2 T3", "ISPY2-3": "T0 T1 T2 T3"}
    assert any("train: 2 metadata patients, all visits 1 | missing T0 0, T1 1, T2 1, T3 1" in m for m in msgs)


def test_existing_tensors_without_config_refused(fake_src, tmp_path):
    (tmp_path / "tens").mkdir()
    (tmp_path / "tens" / "tensors_index.csv").write_text("pid,visit,status\n")
    with pytest.raises(SystemExit, match="without stream_config"):
        step00c.main(_args(fake_src, tmp_path, "x"))


def test_dicom_dir_containing_data_is_refused_and_nothing_deleted(fake_src, tmp_path):
    """--dicom-dir = parent of --out (e.g. $DATA_ROOT) must be refused before anything is deleted."""
    data = tmp_path / "data"
    (data / "weights").mkdir(parents=True)
    (data / "weights" / "w.pt").write_text("x")
    args = _args(fake_src, tmp_path, "o")
    args[args.index("--out") + 1] = str(data / "tensors")
    args[args.index("--dicom-dir") + 1] = str(data)
    with pytest.raises(SystemExit, match="overlaps"):
        step00c.main(args)
    assert (data / "weights" / "w.pt").exists()


def test_unmarked_nonempty_dicom_dir_is_refused(fake_src, tmp_path):
    other = tmp_path / "dicom" / "SOMETHING"
    other.mkdir(parents=True)
    (other / "keep.txt").write_text("x")
    with pytest.raises(SystemExit, match="not created by this script"):
        step00c.main(_args(fake_src, tmp_path, "u"))
    assert (other / "keep.txt").exists()


def test_code_change_refused_unless_accepted(fake_src, tmp_path):
    step00c.main(_args(fake_src, tmp_path, "a", "--limit", "1"))
    p = tmp_path / "tens" / "stream_config.json"
    cfg = json.load(open(p))
    assert cfg["code_md5"] and "git_commit" in cfg
    cfg["code_md5"] = "0" * 32                                      # simulate older step-02 code
    json.dump(cfg, open(p, "w"))
    with pytest.raises(SystemExit, match="code .* changed"):
        step00c.main(_args(fake_src, tmp_path, "b", "--limit", "1"))
    step00c.main(_args(fake_src, tmp_path, "c", "--limit", "1", "--accept-code-change"))
    cfg = json.load(open(p))
    assert cfg["code_md5"] != "0" * 32 and len(cfg["code_changes"]) == 1


def _defaults(src, tmp, run, *extra):
    """Arguments as on the HPC: default visits, unlabelled patients and T0 validation."""
    return ["--local-source", src, "--out", str(tmp / "tens"), "--dicom-dir", str(tmp / "dicom"), "--meta",
            os.path.join(src, "fake_meta.csv"), "--workers", "1", "--results", str(tmp / "res"),
            "--run-name", run, *extra]


def test_defaults_t1_t3_labelled_only_and_t0_validation(fake_src, tmp_path):
    crop = ["--crop", os.path.join(fake_src, "crop")]
    s = step00c.main(_defaults(fake_src, tmp_path, "d", *crop))
    assert s["patients_in_manifest"] == 1 and s["tensors_ok"] == 3          # FAKE-1 has no metadata
    assert sorted(f for f in os.listdir(tmp_path / "tens") if f.endswith(".npy")) == \
        ["FAKE-0_T1.npy", "FAKE-0_T2.npy", "FAKE-0_T3.npy"]                 # the IDC T0 never lands here
    v = s["t0_validation"]
    assert v["sampled"] == v["compared"] == v["equivalent"] == 1 and v["different"] == []
    assert v["r_min"] > 0.999999 and v["dice_min"] == 1.0
    g = pd.read_csv(tmp_path / "tens" / "validate_t0" / "geometry.csv")
    assert g.z_offset[0] == make_fake_idc.CROP_Z0 and g.cbms_center_in_idc[0] == g.idc_center[0]
    assert _listdir(tmp_path / "dicom") == []                              # DICOM and manifest removed
    log = (tmp_path / "res" / "00c_stream_idc" / "d" / "stream.log").read_text()
    assert "with these visits: 1 (excluded)" in log

    s = step00c.main(_defaults(fake_src, tmp_path, "e", *crop, "--include-unlabelled"))
    assert s["patients_in_manifest"] == 2 and s["patients_complete"] == 2
    assert s["t0_validation"]["compared"] == 1                             # kept from the first run
    log = (tmp_path / "res" / "00c_stream_idc" / "e" / "stream.log").read_text()
    assert "(seed 0), 0 to do" in log


def test_t0_validation_flags_different_images(fake_src, tmp_path):
    crop = tmp_path / "crop"
    shutil.copytree(os.path.join(fake_src, "crop"), crop)
    p = crop / "crop_min_dce" / "FAKE-0_spy2_vis1_dce_aqc_2.nii.gz"
    img = nib.load(p)
    nib.save(nib.Nifti1Image(np.random.default_rng(0).random(img.shape), img.affine), p)
    v = step00c.main(_defaults(fake_src, tmp_path, "x", "--crop", str(crop)))["t0_validation"]
    assert v["different"] == ["FAKE-0"] and v["equivalent"] == 0


def test_validation_without_crop_is_refused_at_start(fake_src, tmp_path):
    with pytest.raises(SystemExit, match="needs the BreastDCEDL crop"):
        step00c.main(_defaults(fake_src, tmp_path, "n"))
    assert not (tmp_path / "tens").exists()


def test_02c_then_00c_share_the_index(fake_src, tmp_path):
    """Order used on the HPC: T0 from BreastDCEDL first, then T1-T3 from IDC in the same folder."""
    meta = os.path.join(fake_src, "fake_meta.csv")
    a02c = ["--crop", os.path.join(fake_src, "crop"), "--out", str(tmp_path / "tens"), "--meta", meta,
            "--workers", "1", "--results", str(tmp_path / "res")]
    assert step02c.main(a02c) == 0
    s = step00c.main(_defaults(fake_src, tmp_path, "d", "--validate-t0", "0"))
    assert s["tensors_ok"] == 4
    idx = pd.read_csv(tmp_path / "tens" / "tensors_index.csv").set_index("visit")
    assert idx.source.to_dict() == {"T0": "breastdcedl", "T1": "idc", "T2": "idc", "T3": "idc"}
    assert step02c.main(a02c) == 0                                         # and 02c can be re-run afterwards
    assert len(pd.read_csv(tmp_path / "tens" / "tensors_index.csv")) == 4
