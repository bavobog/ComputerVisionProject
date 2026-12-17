#!/usr/bin/env python3
"""Plots for checking the pipeline by eye. Each subcommand writes one PNG.

map, zoom and errors read a KITTI sequence directory (velodyne/%06d.bin, and for errors poses.txt
and calib.txt) and the poses written by slam: one 3x4 Velodyne pose per line, first one identity.
"""

import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import load_poses, load_velo_to_cam

KEY_BITS = 21  # per axis; with a 0.05 m voxel that is +-52 km around the start
MERGE_POINTS = 4_000_000
MIN_RANGE = 3.0  # m; closer returns are the car itself and draw rings along the trajectory
MAP_RANGE = 50.0  # m
ZOOM_VOXEL = 0.05  # m
ZOOM_MIN_Z = -1.2  # m below the sensor at the centre frame, about 0.5 m above the road


def plot_scan(args):
    pts = np.fromfile(args.bin, dtype=np.float32).reshape(-1, 4)
    near = np.abs(pts[:, :2]).max(axis=1) < args.extent
    x, y, z = pts[near, 0], pts[near, 1], pts[near, 2]
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(x, y, c=z, s=0.2, cmap="viridis", vmin=-2.5, vmax=2.0, linewidths=0)
    ax.plot(0, 0, "r^", ms=8, label="sensor")
    ax.set_aspect("equal")
    ax.set_xlim(-args.extent, args.extent)
    ax.set_ylim(-args.extent, args.extent)
    ax.set_xlabel("x forward [m]")
    ax.set_ylabel("y left [m]")
    ax.set_title(f"{os.path.basename(args.bin)}: {len(pts)} points, top-down")
    ax.legend(loc="upper right")
    fig.colorbar(sc, ax=ax, label="z [m]", shrink=0.8)
    save(fig, args.out)


def voxel_first(points, voxel):
    """Indices of the first point in each occupied voxel."""
    cells = np.floor(points / voxel).astype(np.int64) + (1 << (KEY_BITS - 1))
    keys = (cells[:, 0] << (2 * KEY_BITS)) | (cells[:, 1] << KEY_BITS) | cells[:, 2]
    return np.unique(keys, return_index=True)[1]


def merge(points, labels, voxel):
    points, labels = np.concatenate(points), np.concatenate(labels)
    keep = voxel_first(points, voxel)
    return points[keep], labels[keep]


def aggregate(sequence_dir, poses, frames, voxel, max_range):
    """World points of the given frames, one per voxel, and the frame each point came from.

    The map is re-merged whenever it grows past MERGE_POINTS points, so memory follows the
    size of the mapped area rather than the number of scans.
    """
    points, labels, size = [], [], 0
    for frame in frames:
        scan = np.fromfile(os.path.join(sequence_dir, "velodyne", f"{frame:06d}.bin"), np.float32)
        scan = scan.reshape(-1, 4)[:, :3]
        dist = np.linalg.norm(scan[:, :2], axis=1)
        scan = scan[(dist > MIN_RANGE) & (dist < max_range)]
        world = (scan @ poses[frame, :3, :3].T + poses[frame, :3, 3]).astype(np.float32)
        world = world[voxel_first(world, voxel)]
        points.append(world)
        labels.append(np.full(len(world), frame, np.int32))
        size += len(world)
        if size > MERGE_POINTS:
            merged = merge(points, labels, voxel)
            points, labels, size = [merged[0]], [merged[1]], len(merged[0])
    return merge(points, labels, voxel)


def check_frames(sequence_dir, frames):
    missing = [f for f in frames if not os.path.exists(os.path.join(sequence_dir, "velodyne", f"{f:06d}.bin"))]
    if missing:
        raise ValueError(f"{sequence_dir}: no scan for frames {missing[0]}..{missing[-1]} ({len(missing)} missing)")


def load_run(path):
    poses = load_poses(path)
    if len(poses) == 0:
        raise ValueError(f"{path}: no poses")
    return poses


def plot_map(args):
    poses = load_run(args.poses)
    frames = range(0, len(poses), args.every)
    check_frames(args.sequence_dir, frames)
    points, _ = aggregate(args.sequence_dir, poses, frames, args.voxel, MAP_RANGE)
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
    name = os.path.basename(os.path.normpath(args.sequence_dir))
    ax.set_title(f"sequence {name}: map of {len(frames)} of {len(poses)} scans (every {args.every}), "
                 f"{len(points)} points at {args.voxel} m voxels")
    ax.legend(loc="upper right", markerscale=1.5)
    fig.colorbar(sc, ax=ax, label="z [m]", orientation="horizontal", shrink=0.5, pad=0.08)
    save(fig, args.out)


def plot_zoom(args):
    poses = load_run(args.poses)
    if not 0 <= args.frame < len(poses):
        raise ValueError(f"--frame {args.frame} is outside 0..{len(poses) - 1}")
    frames = range(max(0, args.frame - args.window), min(len(poses), args.frame + args.window + 1))
    check_frames(args.sequence_dir, frames)
    centre = poses[args.frame, :2, 3]
    reach = np.linalg.norm(poses[frames, :2, 3] - centre, axis=1).max() + args.radius * np.sqrt(2)
    points, labels = aggregate(args.sequence_dir, poses, frames, ZOOM_VOXEL, reach)
    near = np.abs(points[:, :2] - centre).max(axis=1) < args.radius
    near &= points[:, 2] > poses[args.frame, 2, 3] + ZOOM_MIN_Z
    points, labels = points[near], labels[near]

    fig, ax = plt.subplots(figsize=(9, 9))
    sc = ax.scatter(points[:, 0], points[:, 1], c=labels, s=0.3, cmap="turbo", vmin=frames[0], vmax=frames[-1],
                    linewidths=0, rasterized=True)
    ax.plot(poses[:, 0, 3], poses[:, 1, 3], color="#191919", lw=1.2, label="estimated trajectory")
    ax.plot(*centre, "^", color="#e8384f", ms=10, label=f"frame {args.frame}")
    ax.set_aspect("equal")
    ax.set_xlim(centre[0] - args.radius, centre[0] + args.radius)
    ax.set_ylim(centre[1] - args.radius, centre[1] + args.radius)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"frames {frames[0]}-{frames[-1]} around frame {args.frame}, coloured by frame")
    ax.legend(loc="upper right")
    fig.colorbar(sc, ax=ax, label="frame", shrink=0.7)
    save(fig, args.out)


def plot_errors(args):
    tr = load_velo_to_cam(os.path.join(args.sequence_dir, "calib.txt"))
    est = tr @ load_run(args.poses) @ np.linalg.inv(tr)
    gt = load_poses(os.path.join(args.sequence_dir, "poses.txt"))
    if len(est) > len(gt):
        raise ValueError(f"{args.poses}: {len(est)} poses but {args.sequence_dir} has {len(gt)}")
    gt = gt[: len(est)]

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
    name = os.path.basename(os.path.normpath(args.sequence_dir))
    top.set_title(f"sequence {name}: estimate vs ground truth over {len(est)} frames "
                  f"(max {t_err.max():.2f} m, {np.abs(h_err).max():.2f} deg)")
    save(fig, args.out)


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


def checked(cast, ok, what):
    def parse(text):
        value = cast(text)
        if not ok(value):
            raise argparse.ArgumentTypeError(f"{text} is not {what}")
        return value
    return parse


positive_int = checked(int, lambda v: v > 0, "a positive integer")
non_negative_int = checked(int, lambda v: v >= 0, "a non-negative integer")
positive_float = checked(float, lambda v: 0 < v < math.inf, "a positive number")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    scan = sub.add_parser("scan", help="top-down view of one velodyne scan, coloured by height")
    scan.add_argument("bin", help="velodyne scan, e.g. data/kitti/00/velodyne/000000.bin")
    scan.add_argument("out", help="PNG to write")
    scan.add_argument("--extent", type=positive_float, default=40.0, help="half-width of the view [m]")
    scan.set_defaults(fn=plot_scan)

    def add_run_args(parser):
        parser.add_argument("sequence_dir", help="KITTI sequence directory, e.g. data/kitti/00")
        parser.add_argument("poses", help="poses as written by slam: one KITTI 3x4 matrix per line, Velodyne frame")
        parser.add_argument("out", help="PNG to write")
        return parser

    map_ = add_run_args(sub.add_parser("map", help="top-down map of the scans placed at their estimated poses"))
    map_.add_argument("--every", type=positive_int, default=5, help="use every Nth scan (default 5)")
    map_.add_argument("--voxel", type=positive_float, default=0.2, help="voxel size of the map [m] (default 0.2)")
    map_.set_defaults(fn=plot_map)

    zoom = add_run_args(sub.add_parser("zoom", help="close-up of the map around one frame, coloured by frame"))
    zoom.add_argument("--frame", type=int, required=True, help="frame to centre on")
    zoom.add_argument("--window", type=non_negative_int, default=10,
                      help="scans to use on each side of --frame (default 10)")
    zoom.add_argument("--radius", type=positive_float, default=20.0, help="half-width of the view [m] (default 20)")
    zoom.set_defaults(fn=plot_zoom)

    errors = add_run_args(sub.add_parser("errors", help="translation and heading error per frame against ground truth"))
    errors.set_defaults(fn=plot_errors)

    args = ap.parse_args()
    try:
        args.fn(args)
    except (OSError, ValueError) as e:
        sys.exit(f"plot.py: {e}")


if __name__ == "__main__":
    main()
