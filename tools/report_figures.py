#!/usr/bin/env python3
"""Every figure of the report, written to report/figures/. Run from anywhere:

    python3 tools/report_figures.py [--only NAME ...]

Reads our KITTI 00-10 run (kitti-results/basic/: poses and per-stage times), the paper's Table I
(kitti-results/table1.csv), and the scans and ground truth in data/kitti/<seq>/. The method figures
rerun the first frames of sequence 00 with build/Release/slam --samples, so build it first. Plots
are vector PDF; renders are PNG, sized for the 5.8 in text width of the report at 300 dpi or more.
"""

import argparse
import csv
import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from evaluate import KITTI_LENGTHS, kitti_metric, segment_errors  # noqa: E402
from figures_3d import SAMPLES_STAGES, cloud_camera  # noqa: E402
from kitti import load_poses, load_run  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402  (installed with matplotlib)
from render import Camera, look_at, project, render  # noqa: E402
from scans import aggregate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "kitti-results", "basic")
OUT = os.path.join(ROOT, "report", "figures")
SEQS = [f"{i:02d}" for i in range(11)]
TEXT_WIDTH = 5.8  # inches, the report's text width; full-width figures are drawn at this size
OURS, PAPER, GT, GREY = "#257de0", "#f47230", "#191919", "#666666"
STAGES = [("load_s", "load", "#257de0"), ("ground_s", "ground and small objects", "#f47230"),
          ("normals_s", "normals and a2D", "#00b894"), ("map_wait_s", "wait for map insert", "#f2a600"),
          ("match_s", "samples and IMLS matching", "#ee7fac"), ("other_s", "other", "#008a17")]
WHITE = np.ones(3)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.color": "#e5e5e5",
                     "grid.linewidth": 0.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def sequence_dir(seq):
    return os.path.join(ROOT, "data", "kitti", seq)


def run(seq):
    """(ground truth, our estimate), camera 0 frame, unaligned."""
    return load_run(sequence_dir(seq), os.path.join(RUN, f"{seq}.txt"))


def paper_t_err():
    with open(os.path.join(ROOT, "kitti-results", "table1.csv")) as f:
        return {r["sequence"]: float(r["paper_t_err_pct"]) for r in csv.DictReader(f)}


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, **({"metadata": {"CreationDate": None}} if name.endswith(".pdf") else {}))
    plt.close(fig)
    print(path)


def save_image(image, name, width_in, draw=None):
    """A rendered RGB image printed width_in inches wide, pixel for pixel, as a 256-colour PNG (a
    third of the size, no visible change). draw(ax) adds legends or marks in pixel coordinates,
    with font sizes in print points."""
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(width_in, width_in * height / width))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.clip(image, 0, 1), interpolation="none")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    if draw:
        draw(ax)
    fig.set_dpi(width / width_in)
    fig.canvas.draw()
    rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    path = os.path.join(OUT, name)
    rgb.quantize(256, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        path, optimize=True, dpi=(width / width_in,) * 2)
    print(path, f"{width}x{height} px, {width / width_in:.0f} dpi at {width_in} in")


def legend(ax, entries):
    handles = [Line2D([], [], ls="", marker="s", ms=6, color=c, label=label) for label, c in entries]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)


# Results: trajectories, KITTI devkit errors, t_err per sequence, time per stage


def draw_trajectory(ax, seq, t_err, paper):
    gt, est = run(seq)
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], color=GT, lw=0.9, label="ground truth")
    ax.plot(est[:, 0, 3], est[:, 2, 3], color=OURS, lw=0.9, ls=(0, (4, 1.5)), label="ours")
    ax.plot(0, 0, "o", color=GT, ms=3.5, label="start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{seq}: t_err {t_err:.2f} % (paper {paper:.2f} %)")


def trajectories(t_err, paper):
    """One vector figure per sequence, half the text width, and all 11 on one page."""
    for seq in SEQS:
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2, TEXT_WIDTH / 2))
        draw_trajectory(ax, seq, t_err[seq], paper[seq])
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, frameon=False)
        save(fig, f"trajectory_{seq}.pdf")

    fig, axes = plt.subplots(4, 3, figsize=(TEXT_WIDTH, 8.2))
    for ax, seq in zip(axes.flat, SEQS):
        draw_trajectory(ax, seq, t_err[seq], paper[seq])
        ax.tick_params(labelsize=6)
    key = axes.flat[-1]
    key.axis("off")
    key.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", fontsize=8, frameon=False,
               title="x vs z [m], camera 0,\nboth start at the origin", title_fontsize=7)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "trajectories.pdf")


def devkit_segments(seqs):
    """(length m, t_err fraction, r_err rad/m, speed m/s) of every devkit segment of the sequences."""
    return np.array([e for seq in seqs for e in segment_errors(*run(seq), KITTI_LENGTHS)])


def binned_errors(seg):
    """Mean errors per segment length, and per speed bin as the devkit draws them: bins of +-2 m/s
    around 2, 4, ..., 24 m/s, with at least 3 segments each."""
    by_length = [(L, seg[seg[:, 0] == L]) for L in KITTI_LENGTHS if (seg[:, 0] == L).any()]
    by_speed = [(v, seg[(seg[:, 3] >= v - 2) & (seg[:, 3] < v + 2)]) for v in range(2, 26, 2)]
    by_speed = [(3.6 * v, g) for v, g in by_speed if len(g) > 2]
    return [(np.array([x for x, _ in bins]), np.array([100 * g[:, 1].mean() for _, g in bins]),
             np.degrees([g[:, 2].mean() for _, g in bins])) for bins in (by_length, by_speed)]


def error_plots(name, seg, title=None):
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 3.9), sharex="col")
    for col, (x, t, r) in enumerate(binned_errors(seg)):
        axes[0, col].plot(x, t, "o-", color=OURS, ms=3)
        axes[1, col].plot(x, r, "o-", color=OURS, ms=3)
    axes[0, 0].set_ylabel("translation error [%]")
    axes[1, 0].set_ylabel("rotation error [deg/m]")
    axes[1, 0].set_xlabel("segment length [m]")
    axes[1, 1].set_xlabel("speed [km/h]")
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
    if title:
        fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    save(fig, name)


def kitti_errors():
    """The devkit's error plots over all segments of 00-10, and per sequence."""
    error_plots("kitti_errors.pdf", devkit_segments(SEQS))
    for seq in SEQS:
        error_plots(f"kitti_errors_{seq}.pdf", devkit_segments([seq]), f"sequence {seq}")


def t_err_bars(t_err, paper):
    pooled_ours = 100 * devkit_segments(SEQS)[:, 1].mean()
    names = SEQS + ["mean", "all\nsegments"]
    ours = [t_err[s] for s in SEQS] + [np.mean(list(t_err.values())), pooled_ours]
    theirs = [paper[s] for s in SEQS] + [np.mean(list(paper.values())), 0.55]  # 0.55: the paper's text
    x = np.arange(len(names)) + np.where(np.arange(len(names)) >= len(SEQS), 0.6, 0)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.3))
    w = 0.38
    for offset, values, colour, label in ((-w / 2, theirs, PAPER, "paper (Table I)"), (w / 2, ours, OURS, "ours")):
        bars = ax.bar(x + offset, values, w - 0.04, color=colour, label=label)
        ax.bar_label(bars, [f"{v:.2f}" for v in values], fontsize=6, padding=1.5, rotation=90)
    ax.set_xticks(x, names)
    ax.set_xlabel("KITTI sequence")
    ax.set_ylabel("t_err [%]")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    save(fig, "t_err.pdf")


def read_times(seq):
    with open(os.path.join(RUN, f"{seq}.times.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def timing():
    """Time per frame by stage: along sequence 00, and the mean of every sequence."""
    fig, (along, means) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.8), width_ratios=(1.6, 1))
    times = read_times("00")
    window = 25
    smooth = [np.convolve(times[k], np.ones(window) / window, mode="valid") for k, _, _ in STAGES]
    frames = times["frame"][window // 2:window // 2 + len(smooth[0])]
    along.stackplot(frames, smooth, colors=[c for _, _, c in STAGES], labels=[s for _, s, _ in STAGES], lw=0)
    along.set_xlim(frames[0], frames[-1])
    along.set_xlabel("frame of sequence 00")
    along.set_ylabel(f"time per frame [s], mean of {window}")
    along.set_ylim(0, 0.6)

    left = np.zeros(len(SEQS))
    for key, label, colour in STAGES:
        mean = np.array([read_times(seq)[key].mean() for seq in SEQS])
        means.barh(SEQS, mean, left=left, color=colour, height=0.75, label=label)
        left += mean
    for i, total in enumerate(left):
        means.text(total + 0.005, i, f"{total:.2f}", va="center", fontsize=6)
    means.invert_yaxis()
    means.set_xlim(0, 0.5)
    means.set_xlabel("mean time per frame [s]")
    means.set_ylabel("sequence")
    means.grid(axis="y", visible=False)
    fig.legend(*along.get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "timing.pdf")


# Method: one scan through the pipeline, from slam --samples

METHOD_SEQ, METHOD_FRAME = "00", 100


def method_scan(slam):
    """The stage file of METHOD_FRAME, from a fresh slam run over the frames before it."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "samples.txt")
        subprocess.run([slam, sequence_dir(METHOD_SEQ), str(METHOD_FRAME + 1), os.path.join(tmp, "poses.txt"),
                        "--samples", str(METHOD_FRAME), path], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        return np.loadtxt(path, ndmin=2)


def method(slam):
    data = method_scan(slam)
    xyz, stage, a2d, normal = data[:, :3], data[:, 3].astype(int), data[:, 4], data[:, 5:8]
    ground, kept = stage == SAMPLES_STAGES["ground"], stage == SAMPLES_STAGES["kept"]
    small, sample = stage == SAMPLES_STAGES["small object"], stage == SAMPLES_STAGES["sample"]
    scan = ground | kept | small
    width, height, print_width = 1800, 1125, TEXT_WIDTH / 2
    camera = look_at(np.array([4.0, 0.0, 0.0]), np.radians(200), 45, 50)

    def shot(mask, colours, name, entries, extra=None):
        image = render(xyz[mask], colours, camera, 0.07, width, height, background=WHITE)

        def draw(ax):
            if extra:
                extra(ax)
            if entries:
                legend(ax, entries)
        save_image(image, name, print_width, draw)

    light, dark = np.array([0.72, 0.72, 0.72]), np.array([0.35, 0.35, 0.35])
    rgb = matplotlib.colors.to_rgb
    shot(scan, np.where(ground[scan, None], rgb(PAPER), dark), "method_ground.png",
         [("ground", PAPER), ("not ground", dark)])
    shot(scan, np.where(small[scan, None], rgb("#ec4647"), light), "method_small_objects.png",
         [("removed small objects", "#ec4647"), ("kept", light)])
    kept_scan = ground | kept
    cmap = plt.get_cmap("viridis")

    def colorbar(ax):
        bar = ax.inset_axes((0.6, 0.86, 0.36, 0.035))
        norm = matplotlib.colors.Normalize(0, 1)
        plt.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=bar, orientation="horizontal")
        bar.set_title("planarity a2D", fontsize=7)
        bar.grid(False)
    shot(kept_scan, cmap(a2d[kept_scan])[:, :3], "method_planarity.png", None, colorbar)
    shot(kept_scan, 0.9 * np.abs(normal[kept_scan]), "method_normals.png",
         [("normal along x (forward)", (0.9, 0, 0)), ("along y (left)", (0, 0.9, 0)), ("along z (up)", (0, 0, 0.9))])

    def samples_on_top(ax):
        cols, rows, _ = project(xyz[sample], camera, width, height)
        ax.scatter(cols, rows, s=4, c="#ec4647", linewidths=0.3, edgecolors="white")
    shot(kept_scan, np.tile(rgb("#7fb5ec"), (kept_scan.sum(), 1)), "method_samples.png",
         [(f"{sample.sum()} selected samples", "#ec4647"), ("scan after small-object removal", "#7fb5ec")],
         samples_on_top)


# Maps: overview and close-ups, rendered like the paper's Fig. 6

# Per sequence: (frame the close-up looks at, camera azimuth from the heading there [deg], elevation, distance [m])
DETAILS = {"00": [(100, 200, 30, 40), (950, 200, 30, 40), (2450, 200, 30, 40), (3000, 200, 30, 40)],
           "06": [(150, 200, 30, 40), (900, 160, 30, 38)]}
# (camera azimuth from the heading at frame 0 [deg], elevation, distance [m], image height for 3600 px wide)
OVERVIEW = {"00": (20, 55, 1000, 2400), "06": (270, 45, 650, 1160)}


def map_overview(seq):
    poses = load_poses(os.path.join(RUN, f"{seq}.txt"))
    points, _ = aggregate(sequence_dir(seq), poses, range(0, len(poses), 5), 0.1, 50.0, 4.5)
    azim, elev, dist, height = OVERVIEW[seq]
    camera = cloud_camera(poses, 0, len(poses), None, azim, elev, dist)
    width = 3600
    image = render(points, np.full((len(points), 3), 0.97), camera, 0.1, width, height)

    def numbers(ax):
        targets = np.array([poses[frame, :3, 3] for frame, *_ in DETAILS[seq]])
        cols, rows, _ = project(targets, camera, width, height)
        for i, (c, r) in enumerate(zip(cols, rows), 1):
            ax.annotate(str(i), (c, r), fontsize=8, fontweight="bold", ha="center", va="center", color="white",
                        bbox=dict(boxstyle="circle,pad=0.25", fc="#ec4647", ec="white", lw=0.6))
    save_image(image, f"map_{seq}.png", TEXT_WIDTH, numbers)


def map_detail(seq, number, frame, azim, elev, dist, radius=45.0):
    """Every scan taken within radius metres of the sensor at frame, on all passes, at fine voxels."""
    poses = load_poses(os.path.join(RUN, f"{seq}.txt"))
    near = np.linalg.norm(poses[:, :3, 3] - poses[frame, :3, 3], axis=1) < radius
    points, _ = aggregate(sequence_dir(seq), poses, np.flatnonzero(near), 0.04, 40.0, 3.0)
    camera = cloud_camera(poses, frame, frame + 1, frame, azim, elev, dist)
    image = render(points, np.full((len(points), 3), 0.97), camera, 0.04, 2200, 1360)
    save_image(image, f"map_{seq}_detail_{number}.png", TEXT_WIDTH)


# The paper's Figure 6 seen from our map: the frames mapped, and the camera fitted to the paper's image
# (eye in world metres, yaw and pitch in degrees). 00 maps only its first pass of the corner, because the
# second pass sits 2-3 m higher in our poses and would show every object twice.
PAPER_VIEWS = {"00": (range(600, 900), (384.89, 1.91, 16.05), 116.31, -19.31),
               "06": (None, (118.16, 33.19, 18.53), 209.93, -15.14)}


def paper_view(seq):
    """Our render alone, and next to the paper's image, at twice the paper image's size."""
    frames, eye, yaw, pitch = PAPER_VIEWS[seq]
    poses = load_poses(os.path.join(ROOT, "kitti-results", "improved", "final", f"{seq}.txt"))
    eye = np.array(eye)
    if frames is None:
        frames = np.flatnonzero(np.linalg.norm(poses[:, :2, 3] - eye[:2], axis=1) < 160)
    points, _ = aggregate(sequence_dir(seq), poses, frames, 0.05, 40.0, 3.0)
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    paper = Image.open(os.path.join(ROOT, "report", "figures_original_paper", f"kitti_sequence_{int(seq)}.jpg"))
    width, height = 2 * paper.width, 2 * paper.height
    image = render(points, np.full((len(points), 3), 0.97), Camera(eye, forward, right, np.cross(right, forward)),
                   0.05, width, height)
    save_image(image, f"paper_view_{seq}.png", TEXT_WIDTH)
    paper = np.asarray(paper.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)) / 255
    gap = np.ones((height, width // 50, 3))
    save_image(np.hstack([paper, gap, np.clip(image, 0, 1)]), f"paper_view_{seq}_side.png", TEXT_WIDTH)


FIGURES = {
    "trajectories": lambda ctx: trajectories(ctx["t_err"], ctx["paper"]),
    "errors": lambda ctx: kitti_errors(),
    "t_err": lambda ctx: t_err_bars(ctx["t_err"], ctx["paper"]),
    "timing": lambda ctx: timing(),
    "method": lambda ctx: method(ctx["slam"]),
    "maps": lambda ctx: [map_overview(seq) for seq in DETAILS],
    "paper_views": lambda ctx: [paper_view(seq) for seq in PAPER_VIEWS],
    "details": lambda ctx: [map_detail(seq, i, *view) for seq in DETAILS for i, view in enumerate(DETAILS[seq], 1)],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES), help="make only these figures")
    ap.add_argument("--slam", default=os.path.join(ROOT, "build", "Release", "slam"), help="slam binary")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ctx = {"slam": args.slam, "paper": paper_t_err(), "t_err": {s: kitti_metric(*run(s))[0] for s in SEQS}}
    for name in args.only:
        FIGURES[name](ctx)


if __name__ == "__main__":
    main()
