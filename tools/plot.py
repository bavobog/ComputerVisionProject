#!/usr/bin/env python3
"""Figures of a slam run. Each subcommand writes one PNG and never opens a window.

map, errors, cloud and trajectory3d read a KITTI sequence directory (velodyne/%06d.bin, and
poses.txt and calib.txt for ground truth) and the poses written by slam: one 3x4 Velodyne pose per
line, first one identity. The figures live in figures_2d.py and figures_3d.py.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import figures_2d  # noqa: E402  (needs the Agg backend chosen first)
import figures_3d  # noqa: E402


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=figures_3d.DPI, bbox_inches="tight")
    print(out)


def add_run_arguments(parser):
    parser.add_argument("sequence_dir", help="KITTI sequence directory, e.g. data/kitti/00")
    parser.add_argument("poses_path", metavar="poses", help="poses written by slam")


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    scan = sub.add_parser("scan", help="top-down view of one velodyne scan, coloured by height")
    scan.add_argument("scan_file", metavar="bin")
    scan.add_argument("out")
    scan.add_argument("--extent", type=float, default=40.0, help="half-width of the view [m]")
    scan.set_defaults(figure=figures_2d.scan)

    map_ = sub.add_parser("map", help="top-down map of the scans placed at their estimated poses")
    add_run_arguments(map_)
    map_.add_argument("out")
    map_.add_argument("--every", type=int, default=5, help="use every Nth scan (default 5)")
    map_.add_argument("--voxel", type=float, default=0.2, help="voxel size of the map [m] (default 0.2)")
    map_.add_argument("--max-range", type=float, default=50.0,
                      help="drop points further from the sensor [m] (default 50)")
    map_.set_defaults(figure=figures_2d.top_down_map)

    errors = sub.add_parser("errors", help="translation and heading error per frame against ground truth")
    add_run_arguments(errors)
    errors.add_argument("out")
    errors.set_defaults(figure=figures_2d.errors)

    cloud = sub.add_parser("cloud", help="3D perspective view of the map, shaded like the paper's figures")
    add_run_arguments(cloud)
    cloud.add_argument("out")
    cloud.add_argument("--frame", type=int, help="look at the sensor at this frame (default: the whole run)")
    cloud.add_argument("--window", type=int, help="use only scans within this many frames of --frame (default: all)")
    cloud.add_argument("--every", type=int, default=5, help="use every Nth scan (default 5)")
    cloud.add_argument("--voxel", type=float, default=0.1,
                       help="voxel size of the map [m]; smaller is sharper but slower (default 0.1)")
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
    cloud.set_defaults(figure=figures_3d.cloud)

    samples = sub.add_parser("samples", help="one scan with the matcher's samples in red, from slam --samples")
    samples.add_argument("samples_file", metavar="samples", help="file written by slam --samples <frame> <file>")
    samples.add_argument("out")
    samples.add_argument("--azim", type=float, default=200.0,
                         help="camera direction, degrees anticlockwise from forward (default 200)")
    samples.add_argument("--elev", type=float, default=40.0, help="camera height above the horizon [deg] (default 40)")
    samples.add_argument("--dist", type=float, default=45.0, help="camera distance from the target [m] (default 45)")
    samples.add_argument("--ahead", type=float, default=8.0, help="look at this point ahead of the sensor [m] (default 8)")
    samples.set_defaults(figure=figures_3d.samples)

    traj = sub.add_parser("trajectory3d", help="estimated and ground-truth trajectories in 3D, aligned")
    add_run_arguments(traj)
    traj.add_argument("out")
    traj.add_argument("--azim", type=float, default=-60.0, help="matplotlib view azimuth [deg] (default -60)")
    traj.add_argument("--elev", type=float, default=30.0, help="matplotlib view elevation [deg] (default 30)")
    traj.set_defaults(figure=figures_3d.trajectory3d)
    return ap


def main():
    options = vars(parser().parse_args())
    figure, out = options.pop("figure"), options.pop("out")
    save(figure(**options), out)


if __name__ == "__main__":
    main()
