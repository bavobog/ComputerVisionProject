#!/usr/bin/env python3
"""Remove slam's heading drift and crab angle from its poses, without ground truth.

slam's heading drifts by a steady rate per metre travelled, about -1 mdeg/m on KITTI. This tool turns every
step shorter than 1.5 m by -rate * its length about the vertical axis of the step's end pose, so the heading
no longer drifts, and the positions follow the corrected headings. Faster steps are left as they are, because
the loops that measured the rate have almost none.

The car drives along the Velodyne's x axis, but slam's straight steps head a small constant angle, the crab, to
the left of it (about 0.28 deg on KITTI). The tool then rotates every step's translation, in the frame of the
step's start pose, by minus the crab: the length-weighted mean heading of the sequence's straight steps.

Poses are 3x4 Velodyne poses, one per line, as slam writes them. The output may overwrite the input.
"""

import argparse

import numpy as np
from kitti import load_poses

# mdeg/m per KITTI sequence, measured once from loop closures on the other recording days (cross-validated by day)
HEADING_DRIFT = {"00": -0.967, "01": -0.967, "02": -0.967, "03": -0.975, "04": -0.983, "05": -0.983,
                 "06": -0.983, "07": -0.983, "08": -0.983, "09": -0.983, "10": -0.983}
OTHER_HEADING_DRIFT = -0.975  # mdeg/m, from all of 00-10's loops, for sequences outside 00-10
MAX_TURNED_STEP = 1.5  # m per frame
STRAIGHT_YAW = np.radians(0.05)  # rad per frame, below which a step counts as straight
MIN_STRAIGHT_STEP = 0.3  # m per frame


def steps(poses):
    """T_k-1^-1 T_k for every frame k after the first."""
    return [np.linalg.inv(previous) @ current for previous, current in zip(poses[:-1], poses[1:])]


def remove_heading_drift(poses, drift):
    """drift in rad per m."""
    out = [poses[0]]
    for step in steps(poses):
        length = np.linalg.norm(step[:3, 3])
        if length < MAX_TURNED_STEP:
            angle = -drift * length
            turn = np.eye(4)
            turn[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            step = step @ turn
        out.append(out[-1] @ step)
    return out


def remove_crab(poses):
    moves = steps(poses)
    weighted_heading = straight_length = 0.0
    for step in moves:
        length = np.linalg.norm(step[:3, 3])
        if abs(np.arctan2(step[1, 0], step[0, 0])) < STRAIGHT_YAW and length > MIN_STRAIGHT_STEP:
            weighted_heading += length * np.arctan2(step[1, 3], step[0, 3])
            straight_length += length
    crab = weighted_heading / straight_length if straight_length > 0 else 0.0
    c, s = np.cos(crab), np.sin(crab)
    out = [poses[0]]
    for step in moves:
        step[:2, 3] = [c * step[0, 3] + s * step[1, 3], -s * step[0, 3] + c * step[1, 3]]
        out.append(out[-1] @ step)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequence", help="KITTI sequence, e.g. 00, which picks the drift rate of its recording day")
    ap.add_argument("poses", help="poses written by slam")
    ap.add_argument("output", help="corrected poses, same format")
    args = ap.parse_args()

    drift = np.radians(HEADING_DRIFT.get(args.sequence, OTHER_HEADING_DRIFT) * 1e-3)
    poses = remove_crab(remove_heading_drift(load_poses(args.poses), drift))
    with open(args.output, "w") as f:
        for pose in poses:
            f.write(" ".join(f"{x:.9f}" for x in pose[:3].ravel()) + "\n")


if __name__ == "__main__":
    main()
