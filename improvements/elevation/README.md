# Elevation correction of 0.18° instead of 0.22°

Based on: main (55688e3). One constant changes in `code/main.cpp`: `elevation.patch`.

## Idea

Section VI-B of the paper raises every KITTI point by 0.22° as seen from the sensor. On main, every
sequence still pitches down at about 1.4 mdeg per metre travelled. That drift is the signature of an
elevation bias that is still there: 0.22° over-corrects. At 0.18° the pitch drift per metre is close
to zero on every recording day.

## Why it works

With a beam-elevation error of slope `d`, flat ground looks like a shallow cone around the sensor.
Two poses `D` apart see two cones with different apexes, so the ground ahead and the ground behind
disagree in height by `±d D`. A least-squares pitch fit absorbs that disagreement as a pitch of
`θ* = d D Σ|xᵢ| / Σ xᵢ²` (`xᵢ` are the samples' forward offsets). The pitch error per metre is
`d Σ|xᵢ| / Σ xᵢ²`. It does not depend on speed and it has the sign of `d`, which is what main shows:
the same pitch rate per metre at any speed, and none while the car stands still.

Lean (`improvements/lean`, build with `nix develop . --command lake build` in that folder):

- `Drift.Elevation.F_eq`, `θstar_minimizes`: `F(θ, c) = F(θ*, 0) + Σ ((θ − θ*) xᵢ + c)²`, so `θ*` is the least-squares pitch.
- `Drift.Elevation.θstar_per_metre`, `θstar_per_metre_pos`: `θ*/D = d Σ|xᵢ| / Σ xᵢ²`, positive when `d > 0`.
- `Drift.Identifiability.perRing_not_injective`, `common_injective_iff`: flat ground cannot separate
  per-ring elevation offsets from the sensor height, but one common offset can be identified. That is why
  this folder changes one global constant and fits no per-ring table.

Assumptions: small angles, balanced samples ahead and behind (`Σ xᵢ = 0`, `Σ sgn xᵢ = 0`), equal weights.

## Departure from the paper

The paper uses 0.22°. We use 0.18°. Nothing else changes.

## How 0.18° was chosen (fitted on ground truth, cross-validated by recording day)

On the screening slices (frames 0-999 of 00, 02, 05, 07, 08 and all of 04), runs at 0.18°, 0.22° and
0.26° give a pitch drift per metre that is linear in the correction. The correction with zero pitch drift is:

| Day | Sequences fitted | Zero-pitch correction |
|---|---|---|
| A (2011-10-03) | 00 0.172°, 02 0.185° | 0.178° |
| B (2011-09-26, seq 03) | not fitted | held out |
| C (2011-09-30) | 04 0.180°, 05 0.188°, 07 0.176°, 08 0.170° | 0.179° |

Day A scored with day C's value and day C scored with day A's value both round to 0.18° at 0.01°, so the
leave-one-day-out run and the single run below are the same run. Sequences 01, 03, 06, 09 and 10 were never
used in the fit.

## Results (full run of 00-10, `tools/evaluate.py`, cross-validated)

| Sequence | Paper | main (9eb89af) | elevation 0.18° | vs main | r_err main | r_err elevation | s/frame |
|---|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.529 | -9.3 % | 0.00220 | 0.00189 | 0.43 |
| 01 | 0.82 | 0.930 | 0.923 | -0.7 % | 0.00166 | 0.00123 | 0.34 |
| 02 | 0.53 | 0.596 | 0.616 | +3.4 % | 0.00192 | 0.00183 | 0.44 |
| 03 | 0.68 | 0.813 | 0.636 | -21.8 % | 0.00331 | 0.00305 | 0.37 |
| 04 | 0.33 | 0.405 | 0.363 | -10.4 % | 0.00147 | 0.00057 | 0.43 |
| 05 | 0.32 | 0.326 | 0.309 | -5.2 % | 0.00182 | 0.00166 | 0.40 |
| 06 | 0.33 | 0.311 | 0.254 | -18.1 % | 0.00139 | 0.00093 | 0.40 |
| 07 | 0.33 | 0.378 | 0.361 | -4.4 % | 0.00231 | 0.00177 | 0.33 |
| 08 | 0.80 | 0.888 | 0.816 | -8.2 % | 0.00254 | 0.00220 | 0.45 |
| 09 | 0.55 | 0.579 | 0.455 | -21.4 % | 0.00181 | 0.00154 | 0.40 |
| 10 | 0.53 | 0.774 | 0.658 | -15.0 % | 0.00250 | 0.00207 | 0.42 |
| Mean of the 11 | 0.52 | 0.598 | 0.538 | -10.1 % | | | |
| All segments (pooled) | 0.55 | 0.622 | 0.582 | -6.5 % | | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.0018 | -12.7 % | | | |

t_err in %, r_err in deg/m. Cost per frame is unchanged (s/frame is wall time with 3 sequences at once on a
Ryzen 7 7800X3D, as for main). The mean (0.538 %), pooled translation (0.582 %) and rotation (0.0018 deg/m)
are still above the paper. The remaining error is
mostly yaw: a heading drift of about -1.3 mdeg per metre on city straights, and a constant 0.28° offset
between the direction of travel and the Velodyne x axis.

## Reproduce

```sh
git worktree add /tmp/elev main && cd /tmp/elev
git apply improvements/elevation/elevation.patch    # from this branch
mkdir -p out
nix develop . --command bash -c 'cmake -S . -B build/Release -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/Release --target slam'
for s in 00 01 02 03 04 05 06 07 08 09 10; do echo $s; done | OMP_WAIT_POLICY=passive xargs -P 3 -I{} \
  sh -c 'build/Release/slam data/kitti/{} $(ls data/kitti/{}/velodyne | wc -l) out/{}.txt'
for s in 00 01 02 03 04 05 06 07 08 09 10; do python3 tools/evaluate.py --results out data/kitti/$s out/$s.txt; done
```

`poses/` holds the poses of the run in the table.
