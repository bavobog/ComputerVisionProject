"""3D figures matching the paper's: the map in perspective (Figs. 1, 4, 5, 6), the matcher's
samples on one scan (Fig. 2), and the trajectory against ground truth in 3D.

Each function returns a matplotlib figure; plot.py saves it.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from figures_2d import sequence_name
from kitti import align, has_ground_truth, load_poses, load_run, load_velo_to_cam
from render import FOV, NEAREST, look_at, project, render
from scans import aggregate, check_frames

DPI = 150  # plot.py saves at this DPI, so an image width pixels wide fills a figure width / DPI inches wide
ESTIMATE_RED, GROUND_TRUTH_BLACK, GROUND_TRUTH_BLUE = "#e8384f", "#191919", "#257de0"
SCAN_BLUE, SAMPLE_RED = "#24a8e0", "#e8130c"
SAMPLES_STAGES = {"ground": 0, "kept": 1, "small object": 2, "sample": 3}  # the stage column of slam --samples


def cloud(sequence_dir, poses_path, frame, window, every, voxel, max_range, min_range, azim, elev, dist, color,
          trajectory, width, height):
    """The map in perspective, shaded like the paper's figures.

    Without frame the camera frames the whole run; with frame it looks at the sensor at that frame,
    and window limits the scans to those within window frames of it.
    """
    poses = load_poses(poses_path)
    centre = frame or 0
    if not 0 <= centre < len(poses):
        raise SystemExit(f"--frame {centre} is outside 0..{len(poses) - 1}")
    lo, hi = (0, len(poses)) if window is None else (max(0, centre - window), min(len(poses), centre + window + 1))
    frames = range(lo, hi, every)
    check_frames(sequence_dir, frames)
    points, labels = aggregate(sequence_dir, poses, frames, voxel, max_range, min_range)

    camera = cloud_camera(poses, lo, hi, frame, azim, elev, dist)
    colours = point_colours(points, labels, lo, hi, color)
    image = render(points, colours, camera, voxel, width, height)

    fig, ax = image_figure(image)
    if trajectory:
        draw_trajectories(ax, sequence_dir, poses, lo, hi, camera, width, height)
    ax.set_title(f"sequence {sequence_name(sequence_dir)}: {len(frames)} scans of frames {lo}-{hi - 1} at their "
                 f"estimated poses, {len(points)} points at {voxel} m voxels, coloured {color}", fontsize=9)
    return fig


def cloud_camera(poses, lo, hi, frame, azim, elev, dist):
    """The camera azim degrees anticlockwise from the vehicle's heading at frame (the first frame
    for the whole run), looking at the sensor there or at the middle of the run."""
    if frame is None:
        track = poses[lo:hi, :3, 3]
        target = (track.min(0) + track.max(0)) / 2
        dist = dist or 0.8 * np.linalg.norm(np.ptp(track[:, :2], axis=0)) / np.tan(FOV / 2) + 30
    else:
        target, dist = poses[frame, :3, 3], dist or 30.0
    heading = np.arctan2(poses[frame or 0, 1, 0], poses[frame or 0, 0, 0]) + np.radians(azim)
    return look_at(target, heading, elev, dist)


def point_colours(points, labels, lo, hi, color):
    """RGB per point: near white as in the paper, or by height, or by the frame it came from."""
    if color == "white":
        return np.full((len(points), 3), 0.97)
    if color == "height":
        zlo, zhi = np.percentile(points[:, 2], [2, 98])
        return plt.get_cmap("viridis")(np.clip((points[:, 2] - zlo) / (zhi - zlo), 0, 1))[:, :3]
    return plt.get_cmap("turbo")((labels - lo) / max(hi - 1 - lo, 1))[:, :3]


def image_figure(image):
    """A figure showing image pixel for pixel, with axes in pixel coordinates."""
    height, width = image.shape[:2]
    fig, ax = pixel_figure(width, height)
    ax.imshow(image, interpolation="none")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    return fig, ax


def pixel_figure(width, height):
    """An empty figure width x height pixels, with axes in pixel coordinates, row 0 at the top."""
    fig = plt.figure(figsize=(width / DPI, height / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def draw_trajectories(ax, sequence_dir, poses, lo, hi, camera, width, height):
    """The estimate in thick red and, if the sequence has it, the aligned ground truth in thin black."""
    paths = [(poses[lo:hi], ESTIMATE_RED, 3.5, "estimated trajectory")]
    if has_ground_truth(sequence_dir):
        gt = ground_truth_in_map(sequence_dir, poses)
        paths.append((gt[lo:hi], GROUND_TRUTH_BLACK, 1.2, "ground truth, aligned"))
    for path, colour, lw, label in paths:
        cols, rows, depth = project(path[:, :3, 3], camera, width, height)
        cols[depth <= NEAREST] = np.nan
        ax.plot(cols, rows, color=colour, lw=lw, label=label, solid_capstyle="round")
    ax.legend(loc="lower right", framealpha=0.85)


def ground_truth_in_map(sequence_dir, est):
    """Ground truth as Velodyne poses, rigidly fitted onto the estimated Velodyne poses est."""
    tr = load_velo_to_cam(os.path.join(sequence_dir, "calib.txt"))
    gt = np.linalg.inv(tr) @ load_poses(os.path.join(sequence_dir, "poses.txt"))[: len(est)] @ tr
    return align(est[: len(gt)], gt)


def samples(samples_file, azim, elev, dist, ahead):
    """Fig. 2: the scan after small-object removal in blue and the matcher's samples in red.

    samples_file is what slam --samples writes: x y z, a stage (SAMPLES_STAGES) and more per line,
    in the vehicle frame. The camera looks at a point ahead metres in front of the sensor.
    """
    data = np.loadtxt(samples_file, ndmin=2)
    stage = data[:, 3].astype(int)
    shown = stage != SAMPLES_STAGES["small object"]
    points, is_sample = data[shown, :3], stage[shown] == SAMPLES_STAGES["sample"]
    camera = look_at(np.array([ahead, 0.0, 0.0]), np.radians(azim), elev, dist)
    width, height = 1600, 1100
    cols, rows, depth = project(points, camera, width, height)
    shown = (depth > NEAREST) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)

    fig, ax = pixel_figure(width, height)
    layers = ((shown & ~is_sample, SCAN_BLUE, 0.6, "scan after small-object removal"),
              (shown & is_sample, SAMPLE_RED, 5.0, "selected samples"))
    for mask, colour, size, label in layers:
        far_first = np.flatnonzero(mask)[np.argsort(-depth[mask])]
        ax.scatter(cols[far_first], rows[far_first], s=size, c=colour, linewidths=0, rasterized=True, label=label)
    ax.legend(loc="lower right", markerscale=4)
    ax.set_title(f"{os.path.basename(samples_file)}: {len(points) - is_sample.sum()} scan points, "
                 f"{is_sample.sum()} samples", fontsize=9)
    return fig


def trajectory3d(sequence_dir, poses_path, azim, elev):
    """Estimate vs ground truth in 3D, aligned, with height stretched so drift in height shows."""
    gt, est = load_run(sequence_dir, poses_path)
    est = align(gt, est)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    for poses, colour, lw, label in ((gt, GROUND_TRUTH_BLUE, 4, "ground truth"),
                                     (est, ESTIMATE_RED, 1.5, "IMLS-SLAM, aligned")):
        x, forward, up = plot_axes(poses)
        ax.plot(x, forward, up, color=colour, lw=lw, label=label)
    x, forward, up = plot_axes(gt[:1])
    ax.plot(x, forward, up, "o", color=GROUND_TRUTH_BLACK, ms=6, label="start")
    stretch = set_limits(ax, np.concatenate([gt, est]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z forward [m]")
    ax.legend(loc="upper left")
    ax.set_title(f"sequence {sequence_name(sequence_dir)}: estimate vs ground truth over {len(est)} frames, "
                 f"aligned\nvertical axis: height [m], drawn {stretch:.1f}x the horizontal scale")
    return fig


def plot_axes(poses):
    """x, forward and up coordinates of camera 0 poses (camera 0: x right, y down, z forward)."""
    return poses[:, 0, 3], poses[:, 2, 3], -poses[:, 1, 3]


def set_limits(ax, poses):
    """Equal scale in x and forward, and a height box a quarter as tall. Returns the height stretch."""
    xyz = np.column_stack(plot_axes(poses))
    lo, hi = xyz.min(0), xyz.max(0)
    centre, span = (lo + hi) / 2, 1.05 * (hi - lo).max()
    z_span = max(1.2 * (hi[2] - lo[2]), 1.0)
    box_z = 0.25
    ax.set_xlim(centre[0] - span / 2, centre[0] + span / 2)
    ax.set_ylim(centre[1] - span / 2, centre[1] + span / 2)
    ax.set_zlim(centre[2] - z_span / 2, centre[2] + z_span / 2)
    ax.set_box_aspect((1, 1, box_z))
    return box_z * span / z_span
