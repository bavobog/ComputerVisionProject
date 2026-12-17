"""Reading KITTI Velodyne scans and merging them into one map at the estimated poses."""

import os

import numpy as np

VERTICAL_ANGLE_CORRECTION = np.radians(0.22)  # the paper's KITTI calibration, as in code/main.cpp
KEY_BITS = 21  # bits per axis of a voxel key; with a 0.05 m voxel that is +-52 km around the start
MERGE_EVERY = 4_000_000  # points collected before the map is thinned to one per voxel again


def scan_path(sequence_dir, frame):
    return os.path.join(sequence_dir, "velodyne", f"{frame:06d}.bin")


def check_frames(sequence_dir, frames):
    missing = [f for f in frames if not os.path.exists(scan_path(sequence_dir, f))]
    if missing:
        raise SystemExit(f"{sequence_dir}: no scan for frames {missing[0]}..{missing[-1]} ({len(missing)} missing)")


def raise_beams(scan):
    """The points with every beam raised by VERTICAL_ANGLE_CORRECTION as seen from the sensor, as slam does."""
    c, s = np.cos(VERTICAL_ANGLE_CORRECTION), np.sin(VERTICAL_ANGLE_CORRECTION)
    r, z = np.hypot(scan[:, 0], scan[:, 1]), scan[:, 2]
    k = np.divide(r * c - z * s, r, out=np.ones_like(r), where=r > 0)
    return np.column_stack([scan[:, :2] * k[:, None], np.where(r > 0, r * s + z * c, z)])


def load_scan(sequence_dir, frame, min_range, max_range):
    """x, y, z of one scan in the sensor frame, beams raised, within the given horizontal distances."""
    scan = np.fromfile(scan_path(sequence_dir, frame), np.float32).reshape(-1, 4)[:, :3]
    scan = raise_beams(scan)
    r = np.linalg.norm(scan[:, :2], axis=1)
    return scan[(r < max_range) & (r >= min_range)]


def voxel_first(points, voxel):
    """Indices of the first point in each occupied voxel."""
    cells = np.floor(points / voxel).astype(np.int64) + (1 << (KEY_BITS - 1))
    keys = (cells[:, 0] << (2 * KEY_BITS)) | (cells[:, 1] << KEY_BITS) | cells[:, 2]
    return np.unique(keys, return_index=True)[1]


def thin(points, labels, voxel):
    """The concatenated points and labels, keeping one point per voxel."""
    points, labels = np.concatenate(points), np.concatenate(labels)
    keep = voxel_first(points, voxel)
    return points[keep], labels[keep]


def aggregate(sequence_dir, poses, frames, voxel, max_range, min_range=0.0):
    """World points of the given frames, one per voxel, and the frame each point came from.

    The map is thinned whenever it grows past MERGE_EVERY points, so memory follows the size of the
    mapped area rather than the number of scans.
    """
    points, labels, size = [], [], 0
    for frame in frames:
        scan = load_scan(sequence_dir, frame, min_range, max_range)
        world = (scan @ poses[frame, :3, :3].T + poses[frame, :3, 3]).astype(np.float32)
        world = world[voxel_first(world, voxel)]
        points.append(world)
        labels.append(np.full(len(world), frame, np.int32))
        size += len(world)
        if size > MERGE_EVERY:
            merged_points, merged_labels = thin(points, labels, voxel)
            points, labels, size = [merged_points], [merged_labels], len(merged_points)
    return thin(points, labels, voxel)
