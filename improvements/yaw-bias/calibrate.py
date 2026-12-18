#!/usr/bin/env python3
"""Measure slam's heading drift per metre from loop closures, per recording day, without ground truth.

usage: calibrate.py <slam poses dir> <loop-closed poses dir> [max step m, default 1.5]

For each KITTI sequence with loops, the pose graph of loopclose adds a small heading turn to slam's steps to close
the loops. Summed over the steps between 0.3 m and the maximum, and divided by their length, that is the drift rate
slam had on those streets. Rates are pooled per recording day (00-02 on 2011-10-03, 03 on 2011-09-26, 04-10 on
2011-09-30). Prints one line per sequence 00-10: the rate to use for it, measured only on the other days.

Both directories hold <seq>.txt in the Velodyne frame, as slam and loopclose write them.
"""

import os
import sys

import numpy as np

from yawbias import DEFAULT_MAX_STEP, read_poses

LOOP_SEQUENCES = ["00", "02", "05", "06", "07", "08", "09"]
DAY = {"00": "A", "01": "A", "02": "A", "03": "B", **{f"{s:02d}": "C" for s in range(4, 11)}}
MIN_STEP = 0.3  # m


def yaw(step):
    return np.arctan2(step[1, 0], step[0, 0])


def day_sums(slam_dir, loop_dir, max_step):
    """Per day: (sum of the yaw loopclose added, metres)."""
    sums = {}
    for seq in LOOP_SEQUENCES:
        odometry = read_poses(os.path.join(slam_dir, f"{seq}.txt"))
        closed = read_poses(os.path.join(loop_dir, f"{seq}.txt"))
        added = metres = 0.0
        for k in range(1, len(odometry)):
            step = np.linalg.inv(odometry[k - 1]) @ odometry[k]
            length = np.linalg.norm(step[:3, 3])
            if MIN_STEP <= length < max_step:
                closed_step = np.linalg.inv(closed[k - 1]) @ closed[k]
                added += np.angle(np.exp(1j * (yaw(closed_step) - yaw(step))))
                metres += length
        day = sums.setdefault(DAY[seq], [0.0, 0.0])
        day[0] += added
        day[1] += metres
    return sums


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    max_step = float(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_MAX_STEP
    sums = day_sums(sys.argv[1], sys.argv[2], max_step)
    for day, (added, metres) in sorted(sums.items()):
        print(f"# day {day}: {-np.degrees(added / metres) * 1e3:.3f} mdeg/m over {metres:.0f} m", file=sys.stderr)
    for seq in sorted(DAY):
        other = [d for d in sums if d != DAY[seq]]
        rate = -sum(sums[d][0] for d in other) / sum(sums[d][1] for d in other)
        print(f"{seq} {np.degrees(rate) * 1e3:.3f}")


if __name__ == "__main__":
    main()
