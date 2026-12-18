# Zero crab: the car drives where it points

Based on: elevation. A pose-file tool, `zerocrab.py`, run on slam's output. Nothing in `code/` changes.
It is meant to run after [loop closure](../loop-closure/); see [combined](../combined/) for the stack.

## Idea

On a straight road the car moves along its own forward axis. Ground truth mostly agrees: its straight steps
(main's pose-file convention, Velodyne frame) head within 0.06° of the Velodyne x axis on 00, 02, 03, 04, 05,
06, 07 and 09, and 0.11° to 0.22° off on 01, 08 and 10. slam's straight steps head 0.23° to 0.34° to the left
of x on every sequence (elevation run: 00 +0.29°, 04 +0.23°, 08 +0.33°). That angle, the crab, is a constant
rotation of every step's translation in the body frame. `zerocrab.py` measures it from slam's own poses and
rotates it out. It uses no ground truth and fits no parameter on it.

## Why it works

Lean (`improvements/lean`, `Drift/Crab.lean`, `Drift/Conjugation.lean`):

- `Drift.Crab.pos_crab`, `pose_crab`: rotating every body-frame step translation by the same angle `δ` rotates
  every position by `δ` and leaves the headings unchanged.
- `Drift.Crab.segErr_heading`, `segErr_translation`: so every KITTI segment error has zero rotation and a
  translation of exactly `2 |sin(δ/2)| ‖p_b − p_a‖`. A crab of 0.28° alone costs 0.49 % on every segment.
- `Drift.Crab.arg_crab_step`, `derotate_recovers`: if the true steps have no crab, the estimate's own step
  heading is `δ`, and de-rotating each step by it recovers the true positions exactly.

Assumptions: planar motion, a crab that is the same on every step, true straight steps along x.

`zerocrab.py` estimates `δ` as the length-weighted mean heading of the straight steps seen so far (yaw under
0.05° per frame, step longer than 0.3 m). It is causal: each output pose depends only on the frames up to it.
`--whole` uses the mean over the whole sequence instead (see [crab-whole](../crab-whole/)).

## Departure from the paper

The paper has no such step. It changes only the translation part of the output poses.

## Results (elevation run + zero-crab, full 00-10, scored like `tools/evaluate.py`)

| Sequence | Paper | main (9eb89af) | elevation + zero-crab | vs main | r_err main | r_err elevation + zero-crab |
|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.513 | -11.9 % | 0.00220 | 0.00189 |
| 01 | 0.82 | 0.930 | 0.523 | -43.8 % | 0.00166 | 0.00123 |
| 02 | 0.53 | 0.596 | 0.704 | +18.1 % | 0.00192 | 0.00183 |
| 03 | 0.68 | 0.813 | 0.639 | -21.4 % | 0.00331 | 0.00305 |
| 04 | 0.33 | 0.405 | 0.256 | -36.8 % | 0.00147 | 0.00057 |
| 05 | 0.32 | 0.326 | 0.397 | +21.9 % | 0.00182 | 0.00166 |
| 06 | 0.33 | 0.311 | 0.180 | -42.0 % | 0.00139 | 0.00093 |
| 07 | 0.33 | 0.378 | 0.291 | -23.1 % | 0.00231 | 0.00177 |
| 08 | 0.80 | 0.888 | 0.904 | +1.8 % | 0.00254 | 0.00220 |
| 09 | 0.55 | 0.579 | 0.447 | -22.9 % | 0.00181 | 0.00154 |
| 10 | 0.53 | 0.774 | 0.905 | +16.9 % | 0.00250 | 0.00207 |
| Mean of the 11 | 0.52 | 0.598 | 0.524 | -12.5 % | | |
| All segments (pooled) | 0.55 | 0.622 | 0.611 | -1.8 % | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.0018 | -12.7 % | | |

t_err in %, r_err in deg/m. On its own the crab removal lowers the mean (0.538 to 0.524 %) but not the pooled
error (0.582 to 0.611 %). The reason is a second, opposite error. slam's heading also drifts by about
-1.3 mdeg per metre on city straights (-4 on 08). Over a few hundred metres that drift turns the path to the
right by about as much as the crab turns it to the left, so on long segments the two cancel. Removing only the
crab leaves the drift uncovered: 02, 05, 08 and 10, the sequences with the most drift, get worse. Loop closure
removes the drift where the car comes back, and after it the crab removal gains on every sequence with loops
except 08. See [combined](../combined/) (round 1: pooled 0.499 %; now 0.485 %).

Cost: under 1 s per sequence in Python. slam is not rerun.

## Reproduce

```sh
mkdir -p out
for s in 00 01 02 03 04 05 06 07 08 09 10; do
  python3 improvements/zero-crab/zerocrab.py improvements/elevation/poses/$s.txt out/$s.txt
  python3 tools/evaluate.py --results out data/kitti/$s out/$s.txt
done
```

`poses/` holds the elevation run after `zerocrab.py`.
