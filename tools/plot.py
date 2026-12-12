#!/usr/bin/env python3
"""Plots for checking the pipeline by eye. Each subcommand writes one PNG."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def load_poses(path):
    rows = np.loadtxt(path, ndmin=2).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def load_tr(calib):
    with open(calib) as f:
        row = next(line for line in f if line.startswith("Tr:"))
    tr = np.eye(4)
    tr[:3, :] = np.array(row.split()[1:], dtype=float).reshape(3, 4)
    return tr


def plot_trajectory(args):
    est = load_poses(args.est)
    tr = load_tr(args.calib)
    gt = np.linalg.inv(tr) @ load_poses(args.gt)[: len(est)] @ tr
    e, g = est[:, :3, 3], gt[:, :3, 3]
    length = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
    drift = np.linalg.norm(e[-1] - g[-1])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(g[:, 0], g[:, 1], "k-", label="ground truth")
    ax.plot(e[:, 0], e[:, 1], "r-", label="IMLS")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title = f"{len(est)} frames, {length:.0f} m, end error {drift:.2f} m ({100 * drift / length:.2f} %)"
    print(title)
    ax.set_title(title)
    ax.legend()
    save(fig, args.out)


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)

    scan = sub.add_parser("scan", help="top-down view of one velodyne scan, coloured by height")
    scan.add_argument("bin")
    scan.add_argument("out")
    scan.add_argument("--extent", type=float, default=40.0, help="half-width of the view [m]")
    scan.set_defaults(fn=plot_scan)

    traj = sub.add_parser("trajectory", help="top-down estimated trajectory against ground truth")
    traj.add_argument("est", help="poses written by slam")
    traj.add_argument("gt", help="KITTI poses.txt")
    traj.add_argument("calib", help="KITTI calib.txt")
    traj.add_argument("out")
    traj.set_defaults(fn=plot_trajectory)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
