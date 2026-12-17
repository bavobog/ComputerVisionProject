#!/usr/bin/env python3
"""Checks tools/evaluate.py on synthetic trajectories. No KITTI download needed."""

import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import kitti_metric  # noqa: E402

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


def run_cli(seq_dir, estimate, results):
    subprocess.run([sys.executable, EVALUATE, seq_dir, estimate, "--results", results, "--runtime", "12.5"], check=True)
    with open(os.path.join(results, "metrics.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_cli_converts_velodyne_poses_and_updates_one_row():
    with tempfile.TemporaryDirectory() as tmp:
        seq_dir = os.path.join(tmp, "07")
        os.makedirs(seq_dir)
        gt = drive(900)
        write_poses(os.path.join(seq_dir, "poses.txt"), gt)
        with open(os.path.join(seq_dir, "calib.txt"), "w") as f:
            f.write("Tr: " + " ".join(f"{v:.12e}" for v in TR_SEQ00[:3].ravel()) + "\n")
        to_velo = lambda cam: np.linalg.inv(TR_SEQ00) @ cam @ TR_SEQ00
        results = os.path.join(tmp, "results")

        write_poses(os.path.join(tmp, "drift.txt"), to_velo(drive(900, scale=1.01)))
        [row] = run_cli(seq_dir, os.path.join(tmp, "drift.txt"), results)
        assert row["segments_m"] == "100-800", row
        assert abs(float(row["t_err_pct"]) - 1.0) < 1e-3, f"1 % scale drift scores 1 %, got {row}"
        assert float(row["r_err_deg_per_100m"]) < 1e-4, row

        write_poses(os.path.join(tmp, "exact.txt"), to_velo(gt))
        [row] = run_cli(seq_dir, os.path.join(tmp, "exact.txt"), results)
        assert float(row["t_err_pct"]) < 1e-4 and float(row["r_err_deg_per_100m"]) < 1e-4, f"GT scores 0, got {row}"
        assert row["frames"] == str(len(gt)) and row["runtime_s"] == "12.5", row
        assert os.path.exists(os.path.join(results, "figures", "07_trajectory.png"))


def test_yaw_drift_scores_its_rate():
    deg_per_100m = 2.0
    est = drive(900, yaw_per_m=np.radians(deg_per_100m) / 100)
    _, r_err, _ = kitti_metric(drive(900), est)
    assert abs(r_err - deg_per_100m) / deg_per_100m < 1e-3, f"expected {deg_per_100m} deg/100 m, got {r_err}"


def test_short_run_uses_short_segments():
    t_err, _, lengths = kitti_metric(drive(45), drive(45, scale=1.02))
    assert lengths == [10, 20, 30, 40], lengths
    assert abs(t_err - 2.0) < 0.1, f"2 % scale drift scores 2 %, got {t_err}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
