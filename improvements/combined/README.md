# Combined: elevation + loop closure + zero crab

Based on: [elevation](../elevation/), [loop-closure](../loop-closure/), [zero-crab](../zero-crab/), in that order.
`run.sh` runs the whole stack from scratch: slam with the elevation patch, `loopclose` on its poses, then
`zerocrab.py` on the result, then `tools/evaluate.py`.

## Idea

Main's drift on KITTI has three parts, each with its own fix:

| Part of the drift | On main | Fix | Ground truth used |
|---|---|---|---|
| Pitch drift from a leftover beam-elevation bias | -1.4 mdeg/m | elevation 0.18° instead of 0.22° | fitted, cross-validated by recording day |
| Heading drift on straights | -1.3 mdeg/m in the city, -4 on 08 | loop closure where the car comes back | none fitted; the search window was sized from drift measured against it, and one gate change saw it (same result with the original gates, see loop-closure) |
| Constant crab between travel and the sensor's x axis | +0.28° | zero-crab, measured from slam's own poses | none fitted; the premise (travel along x) was checked against it |

The heading drift and the crab partly cancel on long segments, so the crab removal pays off only once the loops
have removed the heading drift. The order matters for the same reason: loop closure first, crab removal second.

## Why it works

The Lean statements are in each part's README, all proven in `improvements/lean` (no `sorry`):
`Drift.Elevation` (pitch error per metre `d Σ|xᵢ| / Σ xᵢ²`), `Drift.LoopClosure` (a loop removes a constant
per-step bias exactly), `Drift.Crab` and `Drift.Conjugation` (a constant crab costs `2 |sin(δ/2)|` on every
segment and is recovered exactly from the estimate's own straight steps).

## Departure from the paper

The paper is scan-to-model odometry. This stack changes its elevation constant and adds two steps after slam:
an offline pose graph over detected loops, and a causal crab correction of the output poses.

## Results (full 00-10, scored with `tools/evaluate.py`, cross-validated)

| Sequence | Paper | main (9eb89af) | combined | vs main | r_err main | r_err combined |
|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.432 | -25.9 % | 0.00220 | 0.00138 |
| 01 | 0.82 | 0.930 | 0.523 | -43.8 % | 0.00166 | 0.00123 |
| 02 | 0.53 | 0.596 | 0.523 | -12.3 % | 0.00192 | 0.00121 |
| 03 | 0.68 | 0.813 | 0.639 | -21.4 % | 0.00331 | 0.00305 |
| 04 | 0.33 | 0.405 | 0.256 | -36.8 % | 0.00147 | 0.00057 |
| 05 | 0.32 | 0.326 | 0.169 | -48.3 % | 0.00182 | 0.00074 |
| 06 | 0.33 | 0.311 | 0.174 | -44.2 % | 0.00139 | 0.00073 |
| 07 | 0.33 | 0.378 | 0.275 | -27.3 % | 0.00231 | 0.00148 |
| 08 | 0.80 | 0.888 | 0.789 | -11.1 % | 0.00254 | 0.00151 |
| 09 | 0.55 | 0.579 | 0.450 | -22.3 % | 0.00181 | 0.00111 |
| 10 | 0.53 | 0.774 | 0.905 | +16.9 % | 0.00250 | 0.00207 |
| Mean of the 11 | 0.52 | 0.598 | 0.467 | -22.0 % | | |
| All segments (pooled) | 0.55 | 0.622 | 0.499 | -19.8 % | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.0013 | -39.0 % | | |

t_err in %, r_err in deg/m. Against the paper's Table I: mean 0.467 % vs 0.52 % (-10 %), pooled 0.499 % vs
0.55 % (-9 %), rotation 0.00128 vs 0.0015 deg/m (-15 %). The only parameter fitted on ground truth is the
elevation, and it is cross-validated by recording day, so these are the cross-validated numbers. With the
loop-closure gates as they were before any ground-truth score, the stack gives mean 0.466 %, pooled 0.498 % and
0.00131 deg/m. Loop closure is offline: each pose uses the whole trajectory, unlike the paper's odometry. A check that
uses no ground truth points the same way: on the six screening slices, the matcher's mean squared point-to-plane
residual is lower at 0.18° than at 0.22° on every slice (by 0.1-0.5 %).

Only 10 is worse than main: it has no loop, so its heading drift stays, and the crab removal exposes it (see
zero-crab). 08 keeps the largest error: it revisits its streets in the opposite direction, and its ground truth
is not consistent at the revisits (see loop-closure).

Cost: slam's cost per frame is unchanged (0.33-0.45 s with 3 sequences at once). `loopclose` adds 287 s for all
11 sequences with 4 threads, 1-3 s per loop candidate. `zerocrab.py` takes under 1 s per sequence.

## Reproduce

```sh
nix develop . --command bash improvements/combined/run.sh out     # about an hour; SEQS="04" for a quick check
```

`SEQS=04` and `SEQS=07` (3 loops) rerun from scratch reproduce the table's rows exactly (04: 0.2560 %,
0.000574 deg/m; 07: 0.2746 %, 0.001476 deg/m). `poses/` holds the poses of the
full run in the table.
