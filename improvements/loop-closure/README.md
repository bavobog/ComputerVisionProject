# Offline loop closure

Based on: elevation (f3f78d9), and runs as well on main's poses. Nothing in `code/` changes. This folder builds a
separate tool, `loopclose`, against main's `imls` library. It reads the poses `slam` wrote for a sequence and
writes corrected poses.

## Idea

The paper has no loop closure. On KITTI the remaining drift is slow and consistent: about -1.3 mdeg of heading per
metre on straights, plus pitch. Seven of the eleven sequences (00, 02, 05, 06, 07, 08, 09) drive past places
they have seen before; 08 drives them in the opposite direction. When the car comes back, the scans of the two
visits measure where it really is relative to the first visit. A pose graph then spreads the accumulated error
back along the path. The ground truth is never used, except to score the result and audit the loops.

## Why it works

Lean (`improvements/lean`, `Drift/LoopClosure.lean`):

- `Drift.LoopClosure.corrected_feasible`, `corrected_minimizes`: the least-squares correction of odometry steps
  `uᵢ` under the loop constraint `Σ xᵢ = 0` is `xᵢ = uᵢ − (Σ u) / n`.
- `Drift.LoopClosure.corrected_eq_true`: if the steps carry a constant bias, `uᵢ = vᵢ + b` with `Σ vᵢ = 0`,
  that correction returns the true steps exactly. A loop removes a constant per-step bias completely.

Assumptions: scalar steps (per coordinate), equal weights, a bias equal on every step, an exactly known loop. The
real graph is SE(3) with step-length weights. Loops observe heading and pitch drift. They observe almost nothing
about scale or the crab angle between travel and the sensor axis: a closed loop's displacement is near zero, so
any scale or rotation of it is too. A fit of global scale and crab to the loops gave nonsense (06: -20 % scale,
14° crab). Translation error from crab is therefore not removed here. The crab removal of the bias work
handles it, and it helps most after the loops are closed (results below).

## Method (`src/LoopClosure.cpp`, `src/PoseGraph.cpp`)

1. **Candidates.** One query every 10 m of path. Each query `j` is paired with the nearest earlier frame `i` that
   is at least 300 frames and 150 m of path back, if the estimated positions are within 5 m + 1 % of the path
   between them, capped at 45 m. At true revisits main's estimate is off by up to 18.5 m in xy, 10 m in z,
   4.5° in yaw and 1.8° in tilt (00-09, 0.6 % of path at most), so the window is twice the worst rate.
2. **Bird's-eye search.** Local maps around `i` (±25 m of path) and `j` (±8 m), each in its own frame from the
   estimated poses. The 0.5 m columns with more than 0.8 m of vertical extent are structure. A correlative search
   over x, y and yaw (window ±(3° + 0.003°/m) around the estimate, at most 15°) on a likelihood field: 1 m and 1°
   steps, then the 5 best distinct peaks at 0.25 m and 0.25°.
3. **Height and tilt.** A Huber-weighted plane fit to the height difference of the ground columns both maps see.
4. **IMLS refinement.** Main's `ImlsMatcher` aligns scan `j` with the map around `i` at r = 1.0, 0.5 and then
   0.2 m, using main's observability samples.
5. **Acceptance.** A match passes only if all of these hold:
   - second-best bird's-eye peak below 0.95 of the best;
   - another matcher run moves it by less than 2 cm;
   - the refinement stays within 1 m and 2° of the bird's-eye pose;
   - at least half of scan `j`'s structure points lie within 0.3 m of the map;
   - the inlier samples' normals constrain all three axes (smallest eigenvalue of mean `n nᵀ` at least 0.02);
   - its loop cycle closes with at least two other accepted matches nearby (`requireSupport`).
6. **Pose graph.** Odometry edges with sigma 0.01 m and 2e-4 rad per metre of step. Loop edges with 0.05 m and
   1e-3 rad and a Cauchy kernel. Gauss-Newton, frame 0 fixed.

No threshold was fitted on ground truth, but two choices saw it:

- The candidate window (5 m + 1 % of path, capped at 45 m) was sized from the drift at true revisits measured
  against ground truth on main's run (up to 18.5 m in xy). The window only decides which pairs are tried.
- After a first full run scored against ground truth, where 09 had no accepted loop, the peak-ratio gate went
  from 0.85 to 0.95 and the allowed refinement turn from 1° to 2°. That change saw ground-truth scores. It does
  not carry the result. With the original stricter gates the elevation run gives the same headline:

| Gates | Loops accepted | + loop closure (mean / pooled / rot) | + loop closure + zero-crab |
|---|---|---|---|
| strict (0.85, 1°), before any GT score | 211 of 254 (none in 09) | 0.544 / 0.578 / 0.00131 | 0.466 / 0.498 / 0.00131 |
| shipped (0.95, 2°) | 238 of 254 | 0.556 / 0.587 / 0.00128 | 0.467 / 0.499 / 0.00128 |

On main's poses the stricter gates give 205 loops instead of 237, none in 09, and pooled 0.616 % / 0.0016 deg/m.

## Departure from the paper

The paper is odometry only. This is a back end the paper does not have, run after `slam` on its output.

## False loops: none, and the ground truth is not consistent at revisits

Each accepted loop was checked against ground truth (`tools/loopaudit.cpp`, reporting only). Many differ from it
by 1-6 m, almost all in height. Under the ground-truth relative pose the road surfaces of the two scans disagree by
1-3.9 m at the same spot (02 940:4221 +3.85 m, 08 191:1705 -2.62 m, 00 829:3766 -1.01 m). Under the loop pose they
agree within 0.4 m. In 08 the ground truth is also off horizontally: its x, y and yaw put 17-72 % of scan `j`'s
structure on the scans around `i`, the loop puts 91-98 %. So a loop counts as false only if it is more than 1 m or
1° off ground truth horizontally and ground truth (full, or its x, y, yaw with the loop's height and tilt) fits
the scans at least as well, within 0.02 of overlap. By that test no accepted loop is false, on any input below.
Loops that are that far off ground truth but fit the scans better are counted as ground-truth inconsistent.

This also limits what any loop closure can show on this metric. A loop closure that makes the trajectory
consistent is scored against a reference that is not, which is why 06, 07 and 09 can get worse. An oracle that
uses ground-truth relative poses as loops gains partly by copying those inconsistencies.

## Results (full runs of 00-10, scored like `tools/evaluate.py`)

On the elevation run (`--elevation 0.18`), the poses in `poses/`:

| Sequence | Paper | elevation 0.18° | + loop closure | + loop closure + causal crab removal | r_err elevation 0.18° | r_err + loop closure | loops accepted/candidates |
|---|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.529 | 0.572 | 0.432 | 0.00189 | 0.00138 | 78/79 |
| 01 | 0.82 | 0.923 | 0.923 | 0.523 | 0.00123 | 0.00123 | - |
| 02 | 0.53 | 0.616 | 0.578 | 0.523 | 0.00183 | 0.00121 | 42/56 |
| 03 | 0.68 | 0.636 | 0.636 | 0.639 | 0.00305 | 0.00305 | - |
| 04 | 0.33 | 0.363 | 0.363 | 0.256 | 0.00057 | 0.00057 | - |
| 05 | 0.32 | 0.309 | 0.309 | 0.169 | 0.00166 | 0.00074 | 47/47 |
| 06 | 0.33 | 0.254 | 0.305 | 0.174 | 0.00093 | 0.00073 | 30/30 |
| 07 | 0.33 | 0.361 | 0.405 | 0.275 | 0.00177 | 0.00148 | 3/3 |
| 08 | 0.80 | 0.816 | 0.777 | 0.789 | 0.00220 | 0.00151 | 35/35 |
| 09 | 0.55 | 0.455 | 0.588 | 0.450 | 0.00154 | 0.00111 | 3/4 |
| 10 | 0.53 | 0.658 | 0.658 | 0.905 | 0.00207 | 0.00207 | - |
| Mean of the 11 | 0.52 | 0.538 | 0.556 | 0.467 | | | |
| All segments (pooled) | 0.55 | 0.582 | 0.587 | 0.499 | | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0018 | 0.0013 | 0.0013 | | | |

On main's run (`--elevation 0.22`):

| Sequence | Paper | main (9eb89af) | + loop closure | + loop closure + causal crab removal | r_err main (9eb89af) | r_err + loop closure | loops accepted/candidates |
|---|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.605 | 0.475 | 0.00220 | 0.00177 | 78/79 |
| 01 | 0.82 | 0.930 | 0.930 | 0.527 | 0.00166 | 0.00166 | - |
| 02 | 0.53 | 0.596 | 0.565 | 0.499 | 0.00192 | 0.00133 | 41/56 |
| 03 | 0.68 | 0.813 | 0.813 | 0.796 | 0.00331 | 0.00331 | - |
| 04 | 0.33 | 0.405 | 0.405 | 0.302 | 0.00147 | 0.00147 | - |
| 05 | 0.32 | 0.326 | 0.333 | 0.214 | 0.00182 | 0.00101 | 47/47 |
| 06 | 0.33 | 0.311 | 0.357 | 0.238 | 0.00139 | 0.00124 | 30/30 |
| 07 | 0.33 | 0.378 | 0.426 | 0.296 | 0.00231 | 0.00190 | 3/3 |
| 08 | 0.80 | 0.888 | 0.845 | 0.865 | 0.00254 | 0.00188 | 35/35 |
| 09 | 0.55 | 0.579 | 0.698 | 0.607 | 0.00181 | 0.00147 | 3/4 |
| 10 | 0.53 | 0.774 | 0.774 | 1.031 | 0.00250 | 0.00250 | - |
| Mean of the 11 | 0.52 | 0.598 | 0.614 | 0.532 | | | |
| All segments (pooled) | 0.55 | 0.622 | 0.623 | 0.543 | | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.0016 | 0.0016 | | | |

t_err in %, r_err in deg/m. Without ground truth the loop closure lowers the rotation error on every sequence
with loops: pooled 0.0018 -> 0.0013 deg/m, below the paper. Pooled translation barely moves (0.582 -> 0.587 %).
The loops fix heading but not crab or scale, and 06, 07 and 09 are scored against a ground truth that is
inconsistent at their revisits (above). With the causal crab removal of the bias work after it, the elevation run
beats the paper on all three numbers: mean 0.467 %, pooled 0.499 %, 0.0013 deg/m. Crab removal without the loop
closure gives pooled 0.611 % on the elevation run and 0.650 % on main. It also raises 08 and 10 even after the
loops. The crab removal is not part of this folder.

For reference, ground-truth relative poses used as loops (the oracle, one per 10 frames within 5 m) on main's
run give pooled 0.609 % / 0.0016 deg/m. On main's run this loop closure finds 237 loops in 254 candidates and
none is false. On the elevation run it finds 238 in 254, none false, 53 ground-truth inconsistent.

Cost: 287 s for all 11 sequences with 4 threads on a Ryzen 7 7800X3D shared with other runs (00 95 s, 02 77 s,
05 52 s); 1-3 s per candidate. slam itself is not rerun.

## Reproduce

```sh
# from this branch, data in data/kitti/<seq>
nix develop . --command bash -c 'cmake -S improvements/loop-closure -B build/loopclose -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/loopclose'
mkdir -p out
for s in 00 01 02 03 04 05 06 07 08 09 10; do
  OMP_NUM_THREADS=4 build/loopclose/loopclose data/kitti/$s improvements/elevation/poses/$s.txt out/$s.txt \
    --log out/$s.loops --elevation 0.18
done
for s in 00 01 02 03 04 05 06 07 08 09 10; do python3 tools/evaluate.py --results out data/kitti/$s out/$s.txt; done
ctest --test-dir build/loopclose -R test_pose_graph   # the pose graph test
```

Use `--elevation 0.22` (the default) for poses from main. `loopaudit <seq dir> <poses> <ground truth in the
Velodyne frame> <loops log> [elevation]` prints each accepted loop's overlap under the loop pose and under ground truth.

`poses/` holds the elevation + loop closure run in the first table. `loops/` holds each candidate with its metrics
and measured pose.
