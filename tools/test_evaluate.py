#!/usr/bin/env python3
"""Checks tools/evaluate.py on synthetic trajectories. No KITTI download needed."""

import csv
import os
import subprocess
import sys
import tempfile

try:
    import matplotlib  # noqa: F401
    import numpy as np
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import CSV_FIELDS, kitti_metric, update_csv  # noqa: E402

EVALUATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py")
STEP_M = 0.1  # a segment ends on the first frame past its length, so the overshoot is below 0.1 %
TR_SEQ00 = np.array([
    [4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
    [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
    [9.999738645903e-01, 4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
    [0, 0, 0, 1],
])


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def drive(length_m, scale=1.0, yaw_per_m=0.0):
    """Camera-frame poses moving forward (+z) by STEP_M per frame; scale and yaw_per_m add drift."""
    poses, pose = [np.eye(4)], np.eye(4)
    step = np.eye(4)
    step[:3, :3] = yaw(yaw_per_m * STEP_M)
    step[2, 3] = scale * STEP_M
    for _ in range(int(length_m / STEP_M)):
        pose = pose @ step
        poses.append(pose)
    return np.array(poses)


def write_poses(path, poses):
    np.savetxt(path, poses[:, :3, :].reshape(len(poses), 12), fmt="%.9e")


def write_calib(seq_dir):
    with open(os.path.join(seq_dir, "calib.txt"), "w") as f:
        f.write("Tr: " + " ".join(f"{v:.12e}" for v in TR_SEQ00[:3].ravel()) + "\n")


def run_cli(seq_dir, estimate, results, check=True):
    return subprocess.run([sys.executable, EVALUATE, seq_dir, estimate, "--results", results, "--runtime", "12.5"],
                          check=check, capture_output=True, text=True)


def read_csv(results):
    with open(os.path.join(results, "metrics.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_cli_converts_velodyne_poses_and_updates_one_row():
    with tempfile.TemporaryDirectory() as tmp:
        seq_dir = os.path.join(tmp, "07")
        os.makedirs(seq_dir)
        gt = drive(900)
        write_poses(os.path.join(seq_dir, "poses.txt"), gt)
        write_calib(seq_dir)
        to_velo = lambda cam: np.linalg.inv(TR_SEQ00) @ cam @ TR_SEQ00
        results = os.path.join(tmp, "results")

        write_poses(os.path.join(tmp, "drift.txt"), to_velo(drive(900, scale=1.01)))
        run_cli(seq_dir, os.path.join(tmp, "drift.txt"), results)
        [row] = read_csv(results)
        assert row["segments_m"] == "100-800" and int(row["n_segments"]) > 0, row
        assert abs(float(row["t_err_pct"]) - 1.0) < 1e-3, f"1 % scale drift scores 1 %, got {row}"
        assert float(row["r_err_deg_per_m"]) < 1e-6, row

        write_poses(os.path.join(tmp, "exact.txt"), to_velo(gt))
        run_cli(seq_dir, os.path.join(tmp, "exact.txt"), results)
        [row] = read_csv(results)
        assert float(row["t_err_pct"]) < 1e-4 and float(row["r_err_deg_per_m"]) < 1e-6, f"GT scores 0, got {row}"
        assert row["frames"] == str(len(gt)) and row["runtime_s"] == "12.5", row
        assert os.path.exists(os.path.join(results, "figures", "07_trajectory.png"))


def test_yaw_drift_scores_its_rate():
    est = drive(900, yaw_per_m=np.radians(2.0) / 100)
    r_err = kitti_metric(drive(900), est).r_err_deg_per_m
    assert abs(r_err - 0.02) / 0.02 < 1e-3, f"2 deg/100 m of yaw drift scores 0.02 deg/m, got {r_err}"


def test_short_run_uses_short_segments():
    metric = kitti_metric(drive(45.4), drive(45.4, scale=1.02))
    assert metric.lengths == [10, 20, 30, 40], metric
    assert metric.n_segments == 36 + 26 + 16 + 6, f"a length-L segment starts at each whole meter up to 45 - L, got {metric}"
    assert abs(metric.t_err_pct - 2.0) < 0.1, f"2 % scale drift scores 2 %, got {metric}"


def test_cli_reports_bad_input_without_traceback():
    with tempfile.TemporaryDirectory() as tmp:
        seq_dir = os.path.join(tmp, "11")
        os.makedirs(seq_dir)
        write_calib(seq_dir)
        empty = os.path.join(tmp, "empty.txt")
        open(empty, "w").close()

        garbled = os.path.join(tmp, "garbled.txt")
        with open(garbled, "w") as f:
            f.write("1 0 0 0 0 1 0 0 0 0 1 x\n")

        missing = os.path.join(tmp, "12")
        no_dir = run_cli(missing, empty, tmp, check=False)
        assert no_dir.returncode != 0 and f"{missing}: no such sequence directory" in no_dir.stderr, no_dir.stderr
        no_gt = run_cli(seq_dir, empty, tmp, check=False)
        assert no_gt.returncode != 0 and "ground truth for sequences 00 to 10" in no_gt.stderr, no_gt.stderr
        write_poses(os.path.join(seq_dir, "poses.txt"), drive(20))
        empty_est = run_cli(seq_dir, empty, tmp, check=False)
        assert empty_est.returncode != 0 and "estimate file is empty" in empty_est.stderr, empty_est.stderr
        bad_est = run_cli(seq_dir, garbled, tmp, check=False)
        assert bad_est.returncode != 0 and f"{garbled}: could not convert" in bad_est.stderr, bad_est.stderr
        outputs = [no_dir, no_gt, empty_est, bad_est]
        assert all(len(r.stderr.splitlines()) == 1 for r in outputs), [r.stderr for r in outputs]


def test_csv_with_old_columns_is_replaced():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "metrics.csv")
        with open(path, "w") as f:
            f.write("sequence,frames,segments_m,t_err_pct,r_err_deg_per_100m,runtime_s\n00,200,10-90,1.5,1.8,\n")
        seq_dir = os.path.join(tmp, "07")
        os.makedirs(seq_dir)
        write_poses(os.path.join(seq_dir, "poses.txt"), drive(20))
        write_calib(seq_dir)
        write_poses(os.path.join(tmp, "est.txt"), np.linalg.inv(TR_SEQ00) @ drive(20) @ TR_SEQ00)

        run = run_cli(seq_dir, os.path.join(tmp, "est.txt"), tmp)
        assert "old column layout, replaced" in run.stderr, run.stderr
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == CSV_FIELDS and [r["sequence"] for r in reader] == ["07"]


def test_csv_write_respects_umask_and_cleans_up_on_failure():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "metrics.csv")
        old_umask = os.umask(0o027)
        try:
            update_csv(path, {"sequence": "00"})
        finally:
            os.umask(old_umask)
        assert os.stat(path).st_mode & 0o777 == 0o640, oct(os.stat(path).st_mode)

        try:
            update_csv(path, {"sequence": "01", "unknown_column": 1})
        except ValueError:
            pass
        else:
            raise AssertionError("a row with an unknown column is rejected")
        assert os.listdir(tmp) == ["metrics.csv"], os.listdir(tmp)
        assert [r["sequence"] for r in read_csv(tmp)] == ["00"], "a failed write leaves the old table intact"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
