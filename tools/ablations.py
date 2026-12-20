#!/usr/bin/env python3
"""The paper's ablations (section VI-B, Tables II-V) on KITTI 00-10: run slam once per config and sequence, then score.

    python3 tools/ablations.py run [--configs s10,n1] [--plan]
    python3 tools/ablations.py score

run keeps one queue of (config, sequence) jobs, config by config in CONFIGS order and the longest sequence first, so
a run stopped early leaves whole configs done. It runs 3 jobs at a time and writes kitti-results/ablations/<config>/
<seq>.txt and <seq>.times.csv. A job writes .part files and renames them when slam exits cleanly with every pose, so
a rerun skips finished jobs and redoes killed or failed ones. Each job's wall time and exit status go to
<out>/ablations.log, slam's stderr to <out>/<config>/<seq>.log. Kill it at any time and start it again to go on.

score scores the raw slam poses (no tools/postprocess.py) with tools/evaluate.py's metric, per sequence and over all
segments of the sequences present, next to the n = 100, s = 100 baseline in kitti-results/fixes/slam, and writes
<out>/summary.csv. It needs numpy and matplotlib; run does not.
"""

import argparse
import csv
import ctypes
import datetime
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = {  # priority order; flags added to slam's defaults (n = 100, s = 100, object removal, observability lists)
    "s10": ["--samples-per-list", "10"],
    "s1000": ["--samples-per-list", "1000"],
    "n1": ["--map-scans", "1"],
    "n5": ["--map-scans", "5"],
    "n10": ["--map-scans", "10"],
    "noremoval": ["--no-object-removal"],
    "random": ["--random-sampling"],
    "n300": ["--map-scans", "300"],
}
BASELINE = ("baseline", os.path.join(ROOT, "kitti-results", "fixes", "slam"))
SEQS_LONGEST_FIRST = ["02", "00", "08", "05", "09", "10", "01", "06", "07", "03", "04"]
SLOTS = 3
OMP_THREADS = "5"  # per job, so 3 jobs and their map-insert threads fit the 16 hardware threads


def sequence_table():
    """{seq: (frames, 9eb89af wall s)} from kitti-results/table1.csv, timed 3 sequences at a time."""
    with open(os.path.join(ROOT, "kitti-results", "table1.csv")) as f:
        return {r["sequence"]: (int(r["frames"]), float(r["9eb89af_wall_s"])) for r in csv.DictReader(f)}


def pose_count(path):
    """Poses in a slam output file, 0 if there is none. A run is finished when this is its frame count."""
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def expected_frames(table, seq, limit):
    return min(table[seq][0], limit) if limit else table[seq][0]


LIBC = ctypes.CDLL(None, use_errno=True)
PR_SET_PDEATHSIG = 1


def die_with_runner():
    """Runs in each slam child: the kernel kills it when the runner dies, even by SIGKILL."""
    LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def clock(seconds_from_now):
    return (datetime.datetime.now() + datetime.timedelta(seconds=seconds_from_now)).strftime("%a %H:%M")


def print_plan(jobs, done):
    """Simulates the queue on SLOTS slots with each job's 9eb89af wall time and prints when each config ends."""
    slots = [0.0] * SLOTS
    config_end = {}
    for config, _, _, estimate in jobs:
        i = slots.index(min(slots))
        slots[i] += estimate
        config_end[config] = slots[i]
    print(f"{len(done)} jobs already finished, {len(jobs)} to run, {SLOTS} at a time, OMP_NUM_THREADS="
          f"{os.environ.get('OMP_NUM_THREADS', OMP_THREADS)} per job")
    print("estimated from 9eb89af's wall times (kitti-results/table1.csv); a config may run slower or faster:")
    for config, end in config_end.items():
        pending = sum(1 for c, *_ in jobs if c == config)
        print(f"  {config:10s} {pending:2d} jobs, done after {end / 3600:4.1f} h, at {clock(end)}")


def slam_supports_ablation_flags(slam):
    usage = subprocess.run([slam], capture_output=True, text=True).stderr
    return "--map-scans" in usage and "--random-sampling" in usage


def log(path, message):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def run(args):
    configs = args.configs.split(",") if args.configs else list(CONFIGS)
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        sys.exit(f"unknown configs {unknown}; known: {', '.join(CONFIGS)}")
    if not slam_supports_ablation_flags(args.slam):
        sys.exit(f"{args.slam} has no --map-scans or --random-sampling; rebuild it")
    table = sequence_table()
    seqs = args.seqs.split(",") if args.seqs else SEQS_LONGEST_FIRST

    jobs, done = [], []
    for config in [c for c in CONFIGS if c in configs]:  # CONFIGS order, not the order given
        for seq in [s for s in SEQS_LONGEST_FIRST if s in seqs]:
            frames, wall = table[seq]
            n = expected_frames(table, seq, args.frames)
            if pose_count(os.path.join(args.out, config, f"{seq}.txt")) == n:
                done.append((config, seq))
            else:
                jobs.append((config, seq, n, wall * n / frames))
    print_plan(jobs, done)
    if args.plan:
        return

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "ablations.log")
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", OMP_THREADS)
    running = {}  # Popen -> (config, seq, frames, start time, stderr file)

    def stop(signum, _frame):
        for p in running:
            p.terminate()
        for p in running:
            p.wait()
        log(log_path, f"stopped by signal {signum}; {len(running)} running jobs killed, their .part files stay unfinished")
        sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    started = time.monotonic()
    queue = list(jobs)
    failures = 0
    while queue or running:
        while queue and len(running) < SLOTS:
            config, seq, frames, _ = queue.pop(0)
            base = os.path.join(args.out, config, seq)
            os.makedirs(os.path.dirname(base), exist_ok=True)
            cmd = [args.slam, os.path.join(args.data, seq), str(frames), base + ".txt.part",
                   "--times", base + ".times.csv.part", *CONFIGS[config]]
            stderr = open(base + ".log", "w")
            running[subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr, env=env,
                                     preexec_fn=die_with_runner)] = (
                config, seq, frames, time.monotonic(), stderr)
            log(log_path, f"start {config} {seq} ({frames} frames): {' '.join(cmd)}")
        time.sleep(1)
        for p in [p for p in running if p.poll() is not None]:
            config, seq, frames, start, stderr = running.pop(p)
            stderr.close()
            base = os.path.join(args.out, config, seq)
            poses = pose_count(base + ".txt.part")
            wall = time.monotonic() - start
            if p.returncode == 0 and poses == frames:
                os.replace(base + ".times.csv.part", base + ".times.csv")
                os.replace(base + ".txt.part", base + ".txt")  # last: the poses file marks the job finished
                log(log_path, f"done {config} {seq} {wall:.1f} s")
            else:
                failures += 1
                log(log_path, f"FAIL {config} {seq} {wall:.1f} s: exit {p.returncode}, {poses}/{frames} poses, see {base}.log")
    log(log_path, f"queue empty, {failures} failures, {(time.monotonic() - started) / 3600:.2f} h")


def score(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    from evaluate import KITTI_LENGTHS, SHORT_RUN_LENGTHS, kitti_metric, segment_errors
    from kitti import load_run

    table = sequence_table()
    seqs = sorted(SEQS_LONGEST_FIRST)
    sources = [BASELINE] + [(c, os.path.join(args.out, c)) for c in CONFIGS]
    rows = []
    for config, directory in sources:
        limit = None if config == BASELINE[0] else args.frames
        counts = {s: pose_count(os.path.join(directory, f"{s}.txt")) for s in seqs}
        runs = {s: load_run(os.path.join(args.data, s), os.path.join(directory, f"{s}.txt"))
                for s in seqs if counts[s] == expected_frames(table, s, limit)}
        if not any(counts.values()):
            continue
        for seq, (gt, est) in runs.items():
            t_err, r_err, _ = kitti_metric(gt, est)
            rows.append({"config": config, "sequence": seq, "frames": len(est), "t_err_pct": f"{t_err:.4f}",
                         "r_err_deg_per_m": f"{r_err:.6f}", "note": ""})
        # All segments of the sequences together, as the paper's tables; short runs (smoke tests) fall back to
        # evaluate.py's 10-90 m segments
        segments = [e for gt, est in runs.values() for e in segment_errors(gt, est, KITTI_LENGTHS)]
        if not segments:
            segments = [e for gt, est in runs.values() for e in segment_errors(gt, est, SHORT_RUN_LENGTHS)]
        missing = [s for s in seqs if counts[s] == 0]
        short = [f"{s} ({counts[s]}/{expected_frames(table, s, limit)})" for s in seqs if s not in runs and counts[s]]
        note = "; ".join(([f"missing {' '.join(missing)}"] if missing else []) +
                         ([f"short {' '.join(short)}"] if short else []))
        segs = np.array(segments)
        rows.append({"config": config, "sequence": "all", "frames": sum(len(e) for _, e in runs.values()),
                     "t_err_pct": f"{100 * segs[:, 1].mean():.4f}" if segments else "",
                     "r_err_deg_per_m": f"{np.degrees(segs[:, 2].mean()):.6f}" if segments else "",
                     "note": f"incomplete: {note}" if note else ""})

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "summary.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "sequence", "frames", "t_err_pct", "r_err_deg_per_m", "note"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'config':10s} {'frames':>6s} {'t_err %':>8s} {'r_err deg/m':>11s}  all segments")
    for r in rows:
        if r["sequence"] == "all":
            print(f"{r['config']:10s} {r['frames']:6d} {r['t_err_pct']:>8s} {r['r_err_deg_per_m']:>11s}  {r['note']}")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "score"])
    ap.add_argument("--out", default=os.path.join(ROOT, "kitti-results", "ablations"))
    ap.add_argument("--data", default=os.path.join(ROOT, os.environ.get("IMLS_DATA", "data"), "kitti"),
                    help="KITTI sequence directories (default: $IMLS_DATA/kitti, IMLS_DATA=data)")
    ap.add_argument("--slam", default=os.path.join(ROOT, "build", "Release", "slam"))
    ap.add_argument("--configs", help=f"comma-separated subset of {','.join(CONFIGS)}; run in that fixed order")
    ap.add_argument("--seqs", help="comma-separated subset of 00-10, e.g. 04,03")
    ap.add_argument("--frames", type=int, help="first N frames of each sequence only, for smoke tests; give score"
                                               " the same N")
    ap.add_argument("--plan", action="store_true", help="print the queue plan and exit")
    args = ap.parse_args()
    run(args) if args.command == "run" else score(args)


if __name__ == "__main__":
    main()
