"""Flat figures for checking a run: one scan from above, the map from above, errors per frame.

Each function returns a matplotlib figure; plot.py saves it.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from kitti import align, load_poses, load_run
from scans import aggregate, check_frames


def sequence_name(sequence_dir):
    return os.path.basename(os.path.normpath(sequence_dir))


def scan(scan_file, extent):
    """One Velodyne scan seen from above, coloured by height."""
    pts = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)
    near = np.abs(pts[:, :2]).max(axis=1) < extent
    x, y, z = pts[near, 0], pts[near, 1], pts[near, 2]
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(x, y, c=z, s=0.2, cmap="viridis", vmin=-2.5, vmax=2.0, linewidths=0)
    ax.plot(0, 0, "r^", ms=8, label="sensor")
    ax.set_aspect("equal")
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_xlabel("x forward [m]")
    ax.set_ylabel("y left [m]")
    ax.set_title(f"{os.path.basename(scan_file)}: {len(pts)} points, top-down")
    ax.legend(loc="upper right")
    fig.colorbar(sc, ax=ax, label="z [m]", shrink=0.8)
    return fig


def top_down_map(sequence_dir, poses_path, every, voxel, max_range):
    """The scans placed at their estimated poses, seen from above and coloured by height."""
    poses = load_poses(poses_path)
    frames = range(0, len(poses), every)
    check_frames(sequence_dir, frames)
    points, _ = aggregate(sequence_dir, poses, frames, voxel, max_range)
    points = points[np.argsort(points[:, 2])]
    lo, hi = np.percentile(points[:, 2], [2, 98])

    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], s=0.15, cmap="viridis", vmin=lo, vmax=hi,
                    linewidths=0, rasterized=True)
    ax.plot(poses[:, 0, 3], poses[:, 1, 3], color="#e8384f", lw=1.5, label="estimated trajectory")
    ax.plot(poses[0, 0, 3], poses[0, 1, 3], "o", color="#191919", ms=6, label="start")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"sequence {sequence_name(sequence_dir)}: map of {len(frames)} of {len(poses)} scans "
                 f"(every {every}), {len(points)} points at {voxel} m voxels")
    ax.legend(loc="upper right", markerscale=1.5)
    fig.colorbar(sc, ax=ax, label="z [m]", orientation="horizontal", shrink=0.5, pad=0.08)
    return fig


def errors(sequence_dir, poses_path):
    """Translation and heading error per frame, after aligning the estimate to ground truth."""
    gt, est = load_run(sequence_dir, poses_path)
    est = align(gt, est)
    t_err = np.linalg.norm(est[:, :3, 3] - gt[:, :3, 3], axis=1)
    # camera 0 frame: y points down, so heading is the angle of the forward axis z about y
    yaw_est, yaw_gt = (np.arctan2(p[:, 0, 2], p[:, 2, 2]) for p in (est, gt))
    h_err = np.degrees(np.angle(np.exp(1j * (yaw_est - yaw_gt))))
    frames = np.arange(len(est))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    top.plot(frames, t_err, color="#257de0", lw=1.5)
    top.set_ylabel("translation error [m]")
    bottom.plot(frames, h_err, color="#f47230", lw=1.5)
    bottom.axhline(0, color="#191919", lw=0.8)
    bottom.set_ylabel("heading error [deg]")
    bottom.set_xlabel("frame")
    for ax in (top, bottom):
        ax.grid(color="#e5e5e5", lw=0.8)
    top.set_title(f"sequence {sequence_name(sequence_dir)}: estimate vs ground truth over {len(est)} frames "
                  f"(max {t_err.max():.2f} m, {np.abs(h_err).max():.2f} deg)\n"
                  "estimate rigidly aligned to ground truth over all frames (least squares on positions)")
    return fig
