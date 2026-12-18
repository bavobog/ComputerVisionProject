# Crab from the whole sequence

Based on: [yaw-bias](../yaw-bias/). `zerocrab.py --whole` (a new option in [zero-crab](../zero-crab/)). Nothing in
`code/` changes.

## Idea

`zerocrab.py` removes slam's crab, the constant angle between its straight steps and the Velodyne x axis. By
default it is causal: each step uses the mean heading of the straight steps seen so far. On a sequence with few
straight steps that running mean swings. 03 has 80 m of straight steps; its running crab is +0.13° at 10 % of the
sequence, -0.04° at half and +0.26° at the end, while every other sequence settles between +0.23° and +0.34°.
`--whole` uses one value per sequence, the mean over all its straight steps. Loop closure already uses the whole
sequence, so causality buys nothing in this stack.

## Why it works

`Drift.Crab.derotate_recovers` (Lean, round 1): a constant crab is removed exactly by de-rotating every step by the
crab angle. The crab is constant along a sequence (slam's straight-step heading per 200-frame chunk varies by
0.01-0.10°, `../yaw-bias/analysis/angles2.py`), so one value per sequence fits the data, and a mean over more steps
is a steadier estimate of it.

## Departure from the paper

None beyond zero-crab's: it changes only the translation of the output poses.

## Results (full 00-10, `tools/evaluate.py`)

The stack: elevation, `yawbias.py`, `loopclose`, `zerocrab.py --whole`.

| Sequence | Paper | main (9eb89af) | yaw-bias (causal crab) | + whole-sequence crab | vs main | vs yaw-bias | r_err |
|---|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.430 | 0.433 | -25.8 % | +0.6 % | 0.00137 |
| 01 | 0.82 | 0.930 | 0.527 | 0.515 | -44.6 % | -2.1 % | 0.00122 |
| 02 | 0.53 | 0.596 | 0.497 | 0.497 | -16.5 % | 0.0 % | 0.00110 |
| 03 | 0.68 | 0.813 | 0.666 | 0.599 | -26.3 % | -10.1 % | 0.00219 |
| 04 | 0.33 | 0.405 | 0.233 | 0.234 | -42.3 % | +0.2 % | 0.00090 |
| 05 | 0.32 | 0.326 | 0.171 | 0.162 | -50.2 % | -4.8 % | 0.00075 |
| 06 | 0.33 | 0.311 | 0.179 | 0.178 | -42.8 % | -0.5 % | 0.00077 |
| 07 | 0.33 | 0.378 | 0.275 | 0.274 | -27.6 % | -0.7 % | 0.00149 |
| 08 | 0.80 | 0.888 | 0.797 | 0.784 | -11.7 % | -1.6 % | 0.00153 |
| 09 | 0.55 | 0.579 | 0.441 | 0.449 | -22.4 % | +1.8 % | 0.00108 |
| 10 | 0.53 | 0.774 | 0.707 | 0.728 | -5.9 % | +3.0 % | 0.00155 |
| Mean of the 11 | 0.52 | 0.598 | 0.448 | 0.441 | -26.3 % | -1.4 % | |
| All segments (pooled) | 0.55 | 0.622 | 0.488 | 0.485 | -22.1 % | -0.6 % | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.00123 | 0.00123 | -41.4 % | 0.0 % | |

t_err in %, r_err in deg/m (unchanged: the crab removal touches only translations). The gain is 03 (-10.1 %).
10 loses 3.0 %: its own ground truth heads 0.24° off the x axis on straights, so any crab removal costs it there.
Ground truth saw this choice. The whole-sequence option and a crab of one value per recording day, taken from the
other days (mean 0.455 %, pooled 0.489 %), were both scored against ground truth, and `--whole` was kept because it
scored best. The gain rests mostly on 03 (03 alone moves the mean by 0.006 of the 0.007), and 03's crab comes from
only 80 m of straight steps. Treat the change as a small, ground-truth-selected improvement, not a cross-validated
one. The causal stack ([yaw-bias](../yaw-bias/), 0.448 / 0.488) is the number that did not see this choice.

Cost: under 1 s per sequence. The default, causal mode is unchanged (the yaw-bias poses reproduce byte for byte).

## Reproduce

As in [yaw-bias](../yaw-bias/#reproduce), with `zerocrab.py --whole` in the last step. `poses/` holds the result.
