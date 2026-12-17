#!/usr/bin/env python3
"""Plots for checking the pipeline by eye. Each subcommand writes one PNG.

map, zoom, cloud, errors and trajectory3d read a KITTI sequence directory (velodyne/%06d.bin, and
poses.txt and calib.txt for ground truth) and the poses written by slam: one 3x4 Velodyne pose per
line, first one identity. cloud draws its 3D views with its own z-buffer and the paper's eye-dome
lighting, so it needs nothing beyond numpy and matplotlib and never opens a window.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluate import align, load_poses, load_velo_to_cam

KEY_BITS = 21  # per axis; with a 0.05 m voxel that is +-52 km around the start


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


VERTICAL_ANGLE_CORRECTION = np.radians(0.22)  # the paper's KITTI calibration, as in code/main.cpp


def aggregate(sequence_dir, poses, frames, voxel, max_range, min_range=0.0):
    """World points of the given frames, one per voxel, and the frame each point came from.

    Each scan is first raised by VERTICAL_ANGLE_CORRECTION as seen from the sensor, as slam does
    before estimating, so the points sit where the poses were fitted to them.
    The map is re-merged whenever it grows past a few million points, so memory follows the
    size of the mapped area rather than the number of scans.
    """
    c, s = np.cos(VERTICAL_ANGLE_CORRECTION), np.sin(VERTICAL_ANGLE_CORRECTION)
    points, labels, size = [], [], 0
    for frame in frames:
        scan = np.fromfile(os.path.join(sequence_dir, "velodyne", f"{frame:06d}.bin"), np.float32)
        scan = scan.reshape(-1, 4)[:, :3]
        r, z = np.hypot(scan[:, 0], scan[:, 1]), scan[:, 2]
        k = np.divide(r * c - z * s, r, out=np.ones_like(r), where=r > 0)
        scan = np.column_stack([scan[:, :2] * k[:, None], np.where(r > 0, r * s + z * c, z)])
        r = np.linalg.norm(scan[:, :2], axis=1)
        scan = scan[(r < max_range) & (r >= min_range)]
        world = (scan @ poses[frame, :3, :3].T + poses[frame, :3, 3]).astype(np.float32)
        world = world[voxel_first(world, voxel)]
        points.append(world)
        labels.append(np.full(len(world), frame, np.int32))
        size += len(world)
        if size > 4_000_000:
            merged = merge(points, labels, voxel)
            points, labels, size = [merged[0]], [merged[1]], len(merged[0])
    return merge(points, labels, voxel)


def check_frames(sequence_dir, frames):
    missing = [f for f in frames if not os.path.exists(os.path.join(sequence_dir, "velodyne", f"{f:06d}.bin"))]
    if missing:
        raise SystemExit(f"{sequence_dir}: no scan for frames {missing[0]}..{missing[-1]} ({len(missing)} missing)")


def plot_map(args):
    poses = load_poses(args.poses)
    frames = range(0, len(poses), args.every)
    check_frames(args.sequence_dir, frames)
    points, _ = aggregate(args.sequence_dir, poses, frames, args.voxel, args.max_range)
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
    poses = load_poses(args.poses)
    if not 0 <= args.frame < len(poses):
        raise SystemExit(f"--frame {args.frame} is outside 0..{len(poses) - 1}")
    frames = range(max(0, args.frame - args.window), min(len(poses), args.frame + args.window + 1))
    check_frames(args.sequence_dir, frames)
    centre = poses[args.frame, :2, 3]
    reach = np.linalg.norm(poses[frames, :2, 3] - centre, axis=1).max() + args.radius * np.sqrt(2)
    points, labels = aggregate(args.sequence_dir, poses, frames, args.voxel, reach)
    near = np.abs(points[:, :2] - centre).max(axis=1) < args.radius
    near &= points[:, 2] > poses[args.frame, 2, 3] + args.min_z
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
    est = tr @ load_poses(args.poses) @ np.linalg.inv(tr)
    gt = load_poses(os.path.join(args.sequence_dir, "poses.txt"))
    if len(est) > len(gt):
        raise SystemExit(f"{args.poses}: {len(est)} poses but {args.sequence_dir} has {len(gt)}")
    gt = gt[: len(est)]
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
    name = os.path.basename(os.path.normpath(args.sequence_dir))
    top.set_title(f"sequence {name}: estimate vs ground truth over {len(est)} frames "
                  f"(max {t_err.max():.2f} m, {np.abs(h_err).max():.2f} deg)\n"
                  "estimate rigidly aligned to ground truth over all frames (least squares on positions)")
    save(fig, args.out)


FOV = np.radians(50)  # horizontal field of view of the 3D views
EDL_RADIUS = 4  # pixels (of the image drawn at twice the size) between a pixel and the neighbours it is shaded against
EDL_STRENGTH = 300.0  # how dark a pixel gets per unit of log depth it lies behind its neighbours
MAX_SPLAT = 24  # pixels across the largest point footprint


def look_at(poses, frame, target, azim, elev, dist):
    """Camera eye and its forward, right and up axes, dist metres from target.

    The eye sits azim degrees anticlockwise from the vehicle's heading at frame (180 is behind it)
    and elev degrees above the horizon.
    """
    heading = np.arctan2(poses[frame, 1, 0], poses[frame, 0, 0]) + np.radians(azim)
    elev = np.radians(elev)
    eye = target + dist * np.array([np.cos(elev) * np.cos(heading), np.cos(elev) * np.sin(heading), np.sin(elev)])
    forward = (target - eye) / dist
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return eye, forward, right, np.cross(right, forward)


def project(points, camera, width, height):
    """Pixel column, row and depth of each point; points behind the camera get depth <= 0."""
    eye, forward, right, up = camera
    rel = points - eye
    depth = rel @ forward
    focal = 0.5 * width / np.tan(FOV / 2)
    safe = np.where(depth > 0.1, depth, np.inf)
    return width / 2 + focal * (rel @ right) / safe, height / 2 - focal * (rel @ up) / safe, depth, focal


def render(points, colours, camera, voxel, width, height):
    """RGB image of the points with eye-dome lighting, the shading the paper's figures use.

    Each point covers the pixels its voxel would cover at its depth, so near surfaces stay closed.
    A pixel keeps its nearest point. Eye-dome lighting then darkens every pixel by how far it lies
    behind its neighbours in log depth, which outlines objects and brings out surface relief.
    """
    cols, rows, depth, focal = project(points, camera, width, height)
    size = np.clip(np.round(focal * voxel / np.maximum(depth, 1e-3)), 1, MAX_SPLAT).astype(int)
    seen = (depth > 0.5) & (np.abs(cols - width / 2) < width / 2 + MAX_SPLAT)
    seen &= np.abs(rows - height / 2) < height / 2 + MAX_SPLAT
    cols, rows, depth, size, colours = (a[seen] for a in (cols, rows, depth, size, colours))

    pix, dep, idx = [], [], []
    for s in np.unique(size):
        group = np.flatnonzero(size == s)
        c0, r0 = np.floor(cols[group] - s / 2).astype(int), np.floor(rows[group] - s / 2).astype(int)
        for dr in range(s):
            for dc in range(s):
                c, r = c0 + dc, r0 + dr
                inside = (c >= 0) & (c < width) & (r >= 0) & (r < height)
                pix.append(r[inside] * width + c[inside])
                dep.append(depth[group[inside]])
                idx.append(group[inside])
    pix, dep, idx = np.concatenate(pix), np.concatenate(dep), np.concatenate(idx)
    order = np.lexsort((dep, pix))
    first = order[np.unique(pix[order], return_index=True)[1]]

    log_depth = np.full(width * height, np.nan)
    log_depth[pix[first]] = np.log(dep[first])
    log_depth = log_depth.reshape(height, width)
    rgb = np.zeros((width * height, 3))
    rgb[pix[first]] = colours[idx[first]]
    rgb = rgb.reshape(height, width, 3)

    hit = ~np.isnan(log_depth)
    r = EDL_RADIUS
    padded = np.pad(log_depth, r, constant_values=np.nan)
    behind = np.zeros_like(log_depth)
    for dr, dc in ((-r, 0), (r, 0), (0, -r), (0, r), (-r, -r), (-r, r), (r, -r), (r, r)):
        neighbour = padded[r + dr:r + dr + height, r + dc:r + dc + width]
        behind += np.nan_to_num(np.maximum(log_depth - neighbour, 0))
    shade = np.exp(-EDL_STRENGTH * behind / 8)

    # the paper's backdrop: blue at the top fading to near black at the bottom
    fade = np.linspace(0, 1, height)[:, None, None]
    backdrop = (1 - fade) * np.array([0.07, 0.36, 0.55]) + fade * np.array([0.01, 0.08, 0.14])
    return np.where(hit[..., None], rgb * shade[..., None], backdrop)


def ground_truth_in_map(sequence_dir, est):
    """Ground truth as Velodyne poses, rigidly fitted onto est, or None without poses.txt."""
    path = os.path.join(sequence_dir, "poses.txt")
    if not os.path.exists(path):
        return None
    tr = load_velo_to_cam(os.path.join(sequence_dir, "calib.txt"))
    gt = np.linalg.inv(tr) @ load_poses(path)[: len(est)] @ tr
    return align(est[: len(gt)], gt)


def plot_cloud(args):
    poses = load_poses(args.poses)
    frame = 0 if args.frame is None else args.frame
    if not 0 <= frame < len(poses):
        raise SystemExit(f"--frame {frame} is outside 0..{len(poses) - 1}")
    lo, hi = 0, len(poses)
    if args.window is not None:
        lo, hi = max(0, frame - args.window), min(len(poses), frame + args.window + 1)
    frames = range(lo, hi, args.every)
    check_frames(args.sequence_dir, frames)
    points, labels = aggregate(args.sequence_dir, poses, frames, args.voxel, args.max_range, args.min_range)

    track = poses[lo:hi, :3, 3]
    if args.frame is None:
        target = (track.min(0) + track.max(0)) / 2
        dist = args.dist or 0.8 * np.linalg.norm(np.ptp(track[:, :2], axis=0)) / np.tan(FOV / 2) + 30
    else:
        target, dist = poses[frame, :3, 3], args.dist or 30.0
    camera = look_at(poses, frame, target, args.azim, args.elev, dist)

    if args.color == "white":
        colours = np.full((len(points), 3), 0.97)
    elif args.color == "height":
        zlo, zhi = np.percentile(points[:, 2], [2, 98])
        colours = plt.get_cmap("viridis")(np.clip((points[:, 2] - zlo) / (zhi - zlo), 0, 1))[:, :3]
    else:
        colours = plt.get_cmap("turbo")((labels - lo) / max(hi - 1 - lo, 1))[:, :3]
    # drawn at twice the size and averaged down, which smooths the square point footprints
    image = render(points, colours, camera, args.voxel, 2 * args.width, 2 * args.height)
    image = image.reshape(args.height, 2, args.width, 2, 3).mean(axis=(1, 3))

    fig = plt.figure(figsize=(args.width / 150, args.height / 150))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, interpolation="none")
    lines = []
    if args.trajectory:
        lines.append((poses[lo:hi], "#e8384f", 3.5, "estimated trajectory"))
        gt = ground_truth_in_map(args.sequence_dir, poses)
        if gt is not None:
            lines.append((gt[lo:hi], "#191919", 1.2, "ground truth, aligned"))
    for path, colour, lw, label in lines:
        cols, rows, depth, _ = project(path[:, :3, 3], camera, args.width, args.height)
        cols[depth <= 0.5] = np.nan
        ax.plot(cols, rows, color=colour, lw=lw, label=label, solid_capstyle="round")
    if lines:
        ax.legend(loc="lower right", framealpha=0.85)
    ax.set_xlim(0, args.width)
    ax.set_ylim(args.height, 0)
    ax.axis("off")
    name = os.path.basename(os.path.normpath(args.sequence_dir))
    ax.set_title(f"sequence {name}: {len(frames)} scans of frames {lo}-{hi - 1} at their estimated poses, "
                 f"{len(points)} points at {args.voxel} m voxels, coloured {args.color}", fontsize=9)
    save(fig, args.out)


def plot_samples(args):
    data = np.loadtxt(args.samples, ndmin=2)
    points, is_sample = data[:, :3], data[:, 3] == 1
    poses = np.eye(4)[None]
    camera = look_at(poses, 0, np.array([args.ahead, 0.0, 0.0]), args.azim, args.elev, args.dist)
    width, height = 1600, 1100
    cols, rows, depth, _ = project(points, camera, width, height)
    shown = (depth > 0.5) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)

    fig = plt.figure(figsize=(width / 150, height / 150))
    ax = fig.add_axes([0, 0, 1, 1])
    for mask, colour, size, label in ((shown & ~is_sample, "#24a8e0", 0.6, "scan after small-object removal"),
                                      (shown & is_sample, "#e8130c", 5.0, "selected samples")):
        order = np.flatnonzero(mask)[np.argsort(-depth[mask])]
        ax.scatter(cols[order], rows[order], s=size, c=colour, linewidths=0, rasterized=True, label=label)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.legend(loc="lower right", markerscale=4)
    ax.set_title(f"{os.path.basename(args.samples)}: {len(points) - is_sample.sum()} scan points, "
                 f"{is_sample.sum()} samples", fontsize=9)
    save(fig, args.out)


def plot_trajectory3d(args):
    tr = load_velo_to_cam(os.path.join(args.sequence_dir, "calib.txt"))
    est = tr @ load_poses(args.poses) @ np.linalg.inv(tr)
    gt = load_poses(os.path.join(args.sequence_dir, "poses.txt"))
    if len(est) > len(gt):
        raise SystemExit(f"{args.poses}: {len(est)} poses but {args.sequence_dir} has {len(gt)}")
    gt = gt[: len(est)]
    est = align(gt, est)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    # camera 0 frame: x right, y down, z forward; plot with z up
    for poses, colour, lw, label in ((gt, "#257de0", 4, "ground truth"), (est, "#e8384f", 1.5, "IMLS-SLAM, aligned")):
        x, y, z = poses[:, 0, 3], poses[:, 2, 3], -poses[:, 1, 3]
        ax.plot(x, y, z, color=colour, lw=lw, label=label)
    ax.plot(gt[0, 0, 3], gt[0, 2, 3], -gt[0, 1, 3], "o", color="#191919", ms=6, label="start")
    # equal scale in x and forward; the height box is a quarter as tall, so a few metres of drift show
    both = np.concatenate([gt[:, :3, 3], est[:, :3, 3]])[:, [0, 2, 1]] * [1, 1, -1]
    lo, hi = both.min(0), both.max(0)
    centre, span = (lo + hi) / 2, 1.05 * (hi - lo).max()
    z_span = max(1.2 * (hi[2] - lo[2]), 1.0)
    box_z = 0.25
    ax.set_xlim(centre[0] - span / 2, centre[0] + span / 2)
    ax.set_ylim(centre[1] - span / 2, centre[1] + span / 2)
    ax.set_zlim(centre[2] - z_span / 2, centre[2] + z_span / 2)
    ax.set_box_aspect((1, 1, box_z))
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z forward [m]")
    ax.legend(loc="upper left")
    name = os.path.basename(os.path.normpath(args.sequence_dir))
    stretch = box_z * span / z_span
    ax.set_title(f"sequence {name}: estimate vs ground truth over {len(est)} frames, aligned\n"
                 f"vertical axis: height [m], drawn {stretch:.1f}x the horizontal scale")
    save(fig, args.out)


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    scan = sub.add_parser("scan", help="top-down view of one velodyne scan, coloured by height")
    scan.add_argument("bin")
    scan.add_argument("out")
    scan.add_argument("--extent", type=float, default=40.0, help="half-width of the view [m]")
    scan.set_defaults(fn=plot_scan)

    def with_run(parser):
        parser.add_argument("sequence_dir", help="KITTI sequence directory, e.g. data/kitti/00")
        parser.add_argument("poses", help="poses written by slam")
        parser.add_argument("out")
        return parser

    map_ = with_run(sub.add_parser("map", help="top-down map of the scans placed at their estimated poses"))
    map_.add_argument("--every", type=int, default=5, help="use every Nth scan (default 5)")
    map_.add_argument("--voxel", type=float, default=0.2, help="voxel size of the map [m] (default 0.2)")
    map_.add_argument("--max-range", type=float, default=50.0, help="drop points further from the sensor [m] (default 50)")
    map_.set_defaults(fn=plot_map)

    zoom = with_run(sub.add_parser("zoom", help="close-up of the map around one frame, coloured by frame"))
    zoom.add_argument("--frame", type=int, required=True, help="frame to centre on")
    zoom.add_argument("--window", type=int, default=10, help="use every scan within this many frames (default 10)")
    zoom.add_argument("--radius", type=float, default=20.0, help="half-width of the view [m] (default 20)")
    zoom.add_argument("--voxel", type=float, default=0.05, help="voxel size [m] (default 0.05)")
    zoom.add_argument("--min-z", type=float, default=-1.2,
                      help="drop points lower than this relative to the sensor at --frame, which hides the road [m] "
                           "(default -1.2)")
    zoom.set_defaults(fn=plot_zoom)

    errors = with_run(sub.add_parser("errors", help="translation and heading error per frame against ground truth"))
    errors.set_defaults(fn=plot_errors)

    cloud = with_run(sub.add_parser("cloud", help="3D perspective view of the map, shaded like the paper's figures"))
    cloud.add_argument("--frame", type=int, help="look at the sensor at this frame (default: the whole run)")
    cloud.add_argument("--window", type=int, help="use only scans within this many frames of --frame (default: all)")
    cloud.add_argument("--every", type=int, default=5, help="use every Nth scan (default 5)")
    cloud.add_argument("--voxel", type=float, default=0.2, help="voxel size of the map [m] (default 0.2)")
    cloud.add_argument("--max-range", type=float, default=50.0,
                       help="drop points further from the sensor [m] (default 50)")
    cloud.add_argument("--min-range", type=float, default=4.5,
                       help="drop points nearer to the sensor [m]; these leave a trail along the path (default 4.5)")
    cloud.add_argument("--azim", type=float, default=200.0,
                       help="camera direction, deg anticlockwise from the heading at --frame (default 200, 180 is behind)")
    cloud.add_argument("--elev", type=float, default=35.0, help="camera height above the horizon [deg] (default 35)")
    cloud.add_argument("--dist", type=float,
                       help="camera distance from the target [m] (default: fits the run, or 30 with --frame)")
    cloud.add_argument("--color", choices=["white", "height", "frame"], default="white",
                       help="white as in the paper, or by height or frame (default white)")
    cloud.add_argument("--trajectory", action="store_true",
                       help="draw the estimated trajectory in red, and the aligned ground truth in black if there is one")
    cloud.add_argument("--width", type=int, default=1800, help="image width [px] (default 1800)")
    cloud.add_argument("--height", type=int, default=1100, help="image height [px] (default 1100)")
    cloud.set_defaults(fn=plot_cloud)

    samples = sub.add_parser("samples", help="one scan with the matcher's samples in red, from slam --samples")
    samples.add_argument("samples", help="file written by slam --samples <frame> <file>")
    samples.add_argument("out")
    samples.add_argument("--azim", type=float, default=200.0,
                         help="camera direction, degrees anticlockwise from forward (default 200)")
    samples.add_argument("--elev", type=float, default=40.0, help="camera height above the horizon [deg] (default 40)")
    samples.add_argument("--dist", type=float, default=45.0, help="camera distance from the target [m] (default 45)")
    samples.add_argument("--ahead", type=float, default=8.0, help="look at this point ahead of the sensor [m] (default 8)")
    samples.set_defaults(fn=plot_samples)

    traj = with_run(sub.add_parser("trajectory3d", help="estimated and ground-truth trajectories in 3D, aligned"))
    traj.add_argument("--azim", type=float, default=-60.0, help="matplotlib view azimuth [deg] (default -60)")
    traj.add_argument("--elev", type=float, default=30.0, help="matplotlib view elevation [deg] (default 30)")
    traj.set_defaults(fn=plot_trajectory3d)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
