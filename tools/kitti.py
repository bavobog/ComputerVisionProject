"""Reading KITTI poses and calibration, and the poses slam writes.

Both files hold one 3x4 pose per line. KITTI ground truth (poses.txt) is in the camera 0 frame;
slam writes Velodyne poses, first one identity. calib.txt's Tr moves Velodyne points into camera 0.
"""

import os

import numpy as np


def load_poses(path):
    """4x4 poses, one per line of a file of 3x4 rows."""
    rows = np.loadtxt(path, ndmin=2).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def load_velo_to_cam(calib_path):
    """The 4x4 Tr transform of a calib.txt."""
    with open(calib_path) as f:
        for line in f:
            key, _, values = line.partition(":")
            if key == "Tr":
                tr = np.eye(4)
                tr[:3, :] = np.array(values.split(), dtype=float).reshape(3, 4)
                return tr
    raise SystemExit(f"{calib_path}: no Tr line")


def has_ground_truth(sequence_dir):
    return os.path.exists(os.path.join(sequence_dir, "poses.txt"))


def load_run(sequence_dir, poses_path):
    """(ground truth, estimate), both in the camera 0 frame and one pose per estimated frame.

    The estimate is moved from the Velodyne frame with Tr * P * Tr^-1. It is not aligned.
    """
    tr = load_velo_to_cam(os.path.join(sequence_dir, "calib.txt"))
    est = tr @ load_poses(poses_path) @ np.linalg.inv(tr)
    gt = load_poses(os.path.join(sequence_dir, "poses.txt"))
    if len(est) > len(gt):
        raise SystemExit(f"{poses_path}: {len(est)} poses but {sequence_dir} has {len(gt)}")
    return gt[: len(est)], est


def align(gt, est):
    """est moved by the rotation and translation that best fit its positions to gt's (Kabsch)."""
    p, q = est[:, :3, 3] - est[:, :3, 3].mean(0), gt[:, :3, 3] - gt[:, :3, 3].mean(0)
    u, _, vt = np.linalg.svd(q.T @ p)
    fit = np.eye(4)
    fit[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    fit[:3, 3] = gt[:, :3, 3].mean(0) - fit[:3, :3] @ est[:, :3, 3].mean(0)
    return fit @ est
