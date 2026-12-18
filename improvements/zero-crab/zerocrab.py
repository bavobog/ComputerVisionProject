#!/usr/bin/env python3
"""Remove the crab angle from slam's poses, without ground truth.

usage: zerocrab.py [--whole] <poses in> <poses out>

The car drives along its own forward axis, and on a straight road that is the Velodyne's x axis. slam's
trajectory instead heads a small constant angle c to the left of x on straights (+0.28 deg on KITTI). This
tool rotates every step's translation, in the frame of the step's start pose, by -c. c is the length-weighted
mean heading of the straight steps seen so far (yaw under 0.05 deg per frame, longer than 0.3 m), so each output
pose depends only on the frames up to it. With --whole, c is that mean over the whole sequence, one constant, which
is steadier on sequences with few straight steps. Rotations are left as they are.

Poses are KITTI rows (3x4, row-major) in the Velodyne frame, as slam writes them.
"""

import sys

import numpy as np

STRAIGHT_YAW = np.radians(0.05)  # rad per frame
MIN_STEP = 0.3  # m per frame


def read_poses(path):
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def crab_estimates(steps):
    """The running crab after each step: length-weighted mean heading of the straight steps so far."""
    weighted_heading = length_sum = 0.0
    for step in steps:
        length = np.linalg.norm(step[:3, 3])
        if abs(np.arctan2(step[1, 0], step[0, 0])) < STRAIGHT_YAW and length > MIN_STEP:
            weighted_heading += length * np.arctan2(step[1, 3], step[0, 3])
            length_sum += length
        yield weighted_heading / length_sum if length_sum > 0 else 0.0


def zero_crab(poses, whole=False):
    steps = [np.linalg.inv(previous) @ current for previous, current in zip(poses[:-1], poses[1:])]
    crabs = list(crab_estimates(steps))
    if whole and crabs:
        crabs = [crabs[-1]] * len(crabs)
    out = [poses[0]]
    for step, crab in zip(steps, crabs):
        c, s = np.cos(crab), np.sin(crab)
        corrected = step.copy()
        corrected[:2, 3] = [c * step[0, 3] + s * step[1, 3], -s * step[0, 3] + c * step[1, 3]]
        out.append(out[-1] @ corrected)
    return out


def main():
    args = sys.argv[1:]
    whole = "--whole" in args
    args = [a for a in args if a != "--whole"]
    if len(args) != 2:
        sys.exit(__doc__)
    with open(args[1], "w") as f:
        for pose in zero_crab(read_poses(args[0]), whole):
            f.write(" ".join(f"{x:.9f}" for x in pose[:3].ravel()) + "\n")


if __name__ == "__main__":
    main()
