#!/usr/bin/env python3
"""Score a slam run against KITTI ground truth with the official odometry metric.

Reads <sequence dir>/poses.txt (ground truth, camera 0 frame) and <sequence dir>/calib.txt (Tr),
moves the estimated Velodyne poses into the camera 0 frame with Tr * P * Tr^-1, and computes the
metric of the KITTI devkit (evaluate_odometry.cpp): translational error in % and rotational error
in deg/m, averaged over all segments of 100, 200, ..., 800 m that start every 10 frames.
A run shorter than 100 m has no such segment, so it is scored on segments of 10, 20, ..., 90 m;
the segments_m column of the CSV says which lengths were used.

Updates the sequence's row in <results>/metrics.csv and writes <results>/figures/<seq>_trajectory.png.
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KITTI_LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]
SHORT_RUN_LENGTHS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
STEP_FRAMES = 10
CSV_FIELDS = ["sequence", "frames", "segments_m", "t_err_pct", "r_err_deg_per_m"]


def load_poses(path):
    rows = np.loadtxt(path, ndmin=2).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def load_velo_to_cam(calib_path):
    with open(calib_path) as f:
        for line in f:
            key, _, values = line.partition(":")
            if key == "Tr":
                tr = np.eye(4)
                tr[:3, :] = np.array(values.split(), dtype=float).reshape(3, 4)
                return tr
    raise SystemExit(f"{calib_path}: no Tr line")


def align(gt, est):
    """est moved by the rotation and translation that best fit its positions to gt's (Kabsch)."""
    p, q = est[:, :3, 3] - est[:, :3, 3].mean(0), gt[:, :3, 3] - gt[:, :3, 3].mean(0)
    u, _, vt = np.linalg.svd(q.T @ p)
    fit = np.eye(4)
    fit[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    fit[:3, 3] = gt[:, :3, 3].mean(0) - fit[:3, :3] @ est[:, :3, 3].mean(0)
    return fit @ est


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
    """(translational error %, rotational error deg/m, segment lengths used)."""
    errors = segment_errors(gt, est, KITTI_LENGTHS) or segment_errors(gt, est, SHORT_RUN_LENGTHS)
    if not errors:
        raise SystemExit("run is shorter than 10 m, nothing to score")
    lengths, t_err, r_err = zip(*errors)
    return 100 * np.mean(t_err), np.degrees(np.mean(r_err)), sorted(set(lengths))


def update_csv(path, row):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = {r["sequence"]: r for r in csv.DictReader(f)}
    rows[row["sequence"]] = row
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))


def plot_trajectory(path, seq, gt, est, label):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence_dir", help="KITTI sequence directory holding poses.txt and calib.txt, e.g. data/kitti/00")
    ap.add_argument("estimate", help="poses written by slam: one 3x4 Velodyne pose per line, first one identity")
    ap.add_argument("--results", default="results", help="output directory (default: results)")
    args = ap.parse_args()

    seq = os.path.basename(os.path.normpath(args.sequence_dir))
    tr = load_velo_to_cam(os.path.join(args.sequence_dir, "calib.txt"))
    est = tr @ load_poses(args.estimate) @ np.linalg.inv(tr)
    gt = load_poses(os.path.join(args.sequence_dir, "poses.txt"))
    if len(est) > len(gt):
        raise SystemExit(f"{args.estimate}: {len(est)} poses but sequence {seq} has {len(gt)}")
    gt = gt[: len(est)]

    t_err, r_err, lengths = kitti_metric(gt, est)
    segments = f"{lengths[0]}-{lengths[-1]}" if len(lengths) > 1 else str(lengths[0])
    update_csv(
        os.path.join(args.results, "metrics.csv"),
        {
            "sequence": seq,
            "frames": len(est),
            "segments_m": segments,
            "t_err_pct": f"{t_err:.4f}",
            "r_err_deg_per_m": f"{r_err:.6f}",
        },
    )
    label = f"{t_err:.2f} %, {r_err:.4f} deg/m over {segments} m segments"
    plot_trajectory(os.path.join(args.results, "figures", f"{seq}_trajectory.png"), seq, gt, align(gt, est),
                    label + "\nestimate rigidly aligned to ground truth")
    print(f"sequence {seq}: {len(est)} frames, {label}")


if __name__ == "__main__":
    main()
