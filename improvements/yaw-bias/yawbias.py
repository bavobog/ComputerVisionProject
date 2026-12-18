#!/usr/bin/env python3
"""Remove a constant heading drift per metre from slam's poses, without ground truth.

usage: yawbias.py <poses in> <poses out> <rate mdeg/m> [max step m, default 1.5]

slam's heading drifts by a steady rate per metre travelled (about -1 mdeg/m on KITTI). calibrate.py measures that
rate from loop closures on other recordings. This tool turns every step whose length l is below the maximum by
-rate * l about the vertical axis of its end pose, so the output heading no longer drifts. Positions follow the
corrected headings. Steps longer than the maximum are left as they are, because the loops that measured the rate
have almost no steps that fast. Steps under 0.3 m are turned too, though calibrate.py does not measure on them.

Poses are KITTI rows (3x4, row-major) in the Velodyne frame, as slam writes them.
"""

import sys

import numpy as np

DEFAULT_MAX_STEP = 1.5  # m per frame


def read_poses(path):
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def remove_yaw_rate(poses, rate, max_step):
    """rate in rad per metre."""
    out = [poses[0]]
    for previous, current in zip(poses[:-1], poses[1:]):
        step = np.linalg.inv(previous) @ current
        length = np.linalg.norm(step[:3, 3])
        if length < max_step:
            angle = -rate * length
            turn = np.eye(4)
            turn[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            step = step @ turn
        out.append(out[-1] @ step)
    return out


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    rate = np.radians(float(sys.argv[3]) * 1e-3)
    max_step = float(sys.argv[4]) if len(sys.argv) == 5 else DEFAULT_MAX_STEP
    with open(sys.argv[2], "w") as f:
        for pose in remove_yaw_rate(read_poses(sys.argv[1]), rate, max_step):
            f.write(" ".join(f"{x:.9f}" for x in pose[:3].ravel()) + "\n")


if __name__ == "__main__":
    main()
