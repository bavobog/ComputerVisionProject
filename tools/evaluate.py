#!/usr/bin/env python3
"""Score a slam run against KITTI ground truth with the official odometry metric.

Reads <sequence dir>/poses.txt (ground truth, camera 0 frame) and <sequence dir>/calib.txt (Tr),
moves the estimated Velodyne poses into the camera 0 frame with Tr * P * Tr^-1, and computes the
metric of the KITTI devkit (evaluate_odometry.cpp): translational error in % and rotational error
in deg/m, averaged over all segments of 100, 200, ..., 800 m that start every 10 frames.
A run shorter than 100 m has no such segment, so it is scored on segments of 10, 20, ..., 90 m;
the segments_m column of the CSV says which lengths were used, and n_segments how many segments,
so the rows of several sequences can be pooled into one segment-weighted mean as the devkit does.

Updates the sequence's row in <results>/metrics.csv and writes <results>/figures/<seq>_trajectory.png.
"""

import argparse
import csv
import os
import sys
from typing import NamedTuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KITTI_LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]
SHORT_RUN_LENGTHS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
STEP_FRAMES = 10
CSV_FIELDS = ["sequence", "frames", "segments_m", "n_segments", "t_err_pct", "r_err_deg_per_m", "runtime_s"]


class Metric(NamedTuple):
    t_err_pct: float
    r_err_deg_per_m: float
    lengths: list
    n_segments: int


def load_poses(path):
    with open(path) as f:
        try:
            values = np.array(f.read().split(), dtype=float)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    if values.size % 12:
        raise ValueError(f"{path}: {values.size} numbers, not 12 per pose")
    poses = np.tile(np.eye(4), (values.size // 12, 1, 1))
    poses[:, :3, :] = values.reshape(-1, 3, 4)
    return poses


def load_velo_to_cam(calib_path):
    with open(calib_path) as f:
        for line in f:
            key, _, values = line.partition(":")
            if key == "Tr":
                tr = np.eye(4)
                try:
                    tr[:3, :] = np.array(values.split(), dtype=float).reshape(3, 4)
                except ValueError as e:
                    raise ValueError(f"{calib_path}: Tr: {e}") from None
                return tr
    raise ValueError(f"{calib_path}: no Tr line")


def segment_errors(gt, est, lengths):
    """(length, translation error / length, rotation error in rad / length) for every devkit segment."""
    steps = np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(steps)])
    errors = []
    for first in range(0, len(gt), STEP_FRAMES):
        for length in lengths:
            beyond = np.nonzero(dist[first:] > dist[first] + length)[0]
            if len(beyond) == 0:
                continue
            last = first + beyond[0]
            delta_gt = np.linalg.inv(gt[first]) @ gt[last]
            delta_est = np.linalg.inv(est[first]) @ est[last]
            error = np.linalg.inv(delta_est) @ delta_gt
            cos = np.clip(0.5 * (np.trace(error[:3, :3]) - 1.0), -1.0, 1.0)
            errors.append((length, np.linalg.norm(error[:3, 3]) / length, np.arccos(cos) / length))
    return errors


def kitti_metric(gt, est):
    errors = segment_errors(gt, est, KITTI_LENGTHS) or segment_errors(gt, est, SHORT_RUN_LENGTHS)
    if not errors:
        raise ValueError("run is shorter than 10 m, nothing to score")
    lengths, t_err, r_err = zip(*errors)
    return Metric(100 * np.mean(t_err), np.degrees(np.mean(r_err)), sorted(set(lengths)), len(errors))


def update_csv(path, row):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == CSV_FIELDS:
                rows = {r["sequence"]: r for r in reader}
            elif reader.fieldnames:
                print(f"{path}: old column layout, replaced with a new table", file=sys.stderr)
    rows[row["sequence"]] = row
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    f = open(tmp, "w", newline="")
    try:
        with f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def plot_trajectory(path, seq, gt, est, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], color="#257de0", lw=2, label="ground truth")
    ax.plot(est[:, 0, 3], est[:, 2, 3], color="#f47230", lw=2, label="IMLS-SLAM")
    ax.plot(0, 0, "o", color="#191919", ms=8, label="start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title(f"sequence {seq}, {len(est)} frames, {label}")
    ax.legend(loc="best")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate(seq_dir, estimate, runtime, results):
    seq = os.path.basename(os.path.abspath(seq_dir))
    if not os.path.isdir(seq_dir):
        raise ValueError(f"{seq_dir}: no such sequence directory")
    poses_path = os.path.join(seq_dir, "poses.txt")
    if not os.path.exists(poses_path):
        raise ValueError(f"{poses_path} not found; KITTI has ground truth for sequences 00 to 10 only")
    tr = load_velo_to_cam(os.path.join(seq_dir, "calib.txt"))
    est = load_poses(estimate)
    if len(est) == 0:
        raise ValueError(f"{estimate}: estimate file is empty")
    est = tr @ est @ np.linalg.inv(tr)
    gt = load_poses(poses_path)
    if len(est) > len(gt):
        raise ValueError(f"{estimate}: {len(est)} poses but sequence {seq} has {len(gt)}")
    gt = gt[: len(est)]

    metric = kitti_metric(gt, est)
    lengths = metric.lengths
    segments = f"{lengths[0]}-{lengths[-1]}" if len(lengths) > 1 else str(lengths[0])
    update_csv(
        os.path.join(results, "metrics.csv"),
        {
            "sequence": seq,
            "frames": len(est),
            "segments_m": segments,
            "n_segments": metric.n_segments,
            "t_err_pct": f"{metric.t_err_pct:.4f}",
            "r_err_deg_per_m": f"{metric.r_err_deg_per_m:.6f}",
            "runtime_s": "" if runtime is None else f"{runtime:.1f}",
        },
    )
    label = f"{metric.t_err_pct:.2f} %, {metric.r_err_deg_per_m:.5f} deg/m over {segments} m segments"
    plot_trajectory(os.path.join(results, "figures", f"{seq}_trajectory.png"), seq, gt, est, label)
    print(f"sequence {seq}: {len(est)} frames, {metric.n_segments} segments, {label}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence_dir", help="KITTI sequence directory holding poses.txt and calib.txt, e.g. data/kitti/00")
    ap.add_argument("estimate", help="poses written by slam: one 3x4 Velodyne pose per line, first one identity")
    ap.add_argument("--runtime", type=float, help="wall time of the slam run in seconds, stored in the CSV")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"),
                    help="output directory (default: results in the project root)")
    args = ap.parse_args()
    try:
        evaluate(args.sequence_dir, args.estimate, args.runtime, args.results)
    except (OSError, ValueError) as e:
        sys.exit(f"evaluate.py: {e}")


if __name__ == "__main__":
    main()
