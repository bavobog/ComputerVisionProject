# Yaw bias: remove the heading drift that loops measure

Based on: [combined](../combined/) (elevation, loop closure, zero crab). Two pose-file tools, `calibrate.py` and
`yawbias.py`. Nothing in `code/` changes. The step runs between slam and loop closure.

## Idea

slam's heading drifts by a steady rate per metre: about -1 mdeg/m on city streets. Loop closure removes that drift
only where the car comes back. Sequences 01, 03, 04 and 10 have no loop, and on 10 the drift stays (combined 0.905 %,
worse than main). The loops of the other recordings measure the rate without ground truth. This step removes that
measured rate from every sequence, loops or not.

## What causes the drift

Screening runs on the round-1 slices (frames 0-999 of 00, 02, 05, 07, 08 and all of 04). Crab angles and residuals
use no ground truth; heading drift on straights is measured against it.

- **A static distortion, not the map's history.** The crab angle of slam's straight steps is +0.27° to +0.32° at
  every speed from 0.3 to 3 m per frame. Played backwards, slam keeps the physical sign of its crab, its heading
  drift and its pitch drift on all six screening slices. A bias that comes from the map lying behind the car would
  flip when the scans play backwards. A bias that comes from a distortion fixed in the sensor frame is linear in the
  body displacement and keeps its physical sign. That is the elevation story again (`Drift.Elevation`).
- **It acts through the wall points.** An extra tangential offset of the upper laser block (the beams that hit walls)
  moves the crab and the drift. The same offset on the lower block (ground) moves nothing. `Drift.Offset` proves the
  sign: a tangential offset `δ` makes every point beside the path seem to slide sideways against `δ` when the car
  moves forward, so the matcher reports a crab with the sign of `δ`.
- **It is not a tangential offset of the data.** Offsets of -3 to -14 cm lower the crab and the drift, but the
  matcher's rms point-to-plane residual rises at every step (00: 21.45 to 22.81 mm), the drift crosses zero near -6 cm and the crab
  near -14 cm. A real offset would lower the residual and zero both at one value. A range offset of ±3 cm, a map
  without small objects, and 300 instead of 100 samples per list do not touch it either.
- **Pairwise checks cannot see it, loops can.** A bias linear in the displacement is the same on every
  forward and backward pair of scans, so no scan-to-scan consistency test exposes it. A closed loop does.
  `Drift.BiasTransfer`: if every step carries `b` per metre, a loop measures `b` exactly, and removing it from another
  drive with the same bias gives its true steps.
- **The correction belongs on the output.** Turning each matched pose inside slam by the same rate barely changes
  the drift (heading drift on straights, against ground truth, 00 -0.94 to -0.86 mdeg/m; 02, 04, 05, 07, 08 move by 0.06-0.11). The matcher aligns each scan to its map, so it
  pulls the pose back. `Drift.Compensation`, in the map-age model of `Drift.MapAge`: a correction `c` inside the loop
  changes the drift rate by `c / ā`, where `ā` is the map's mean age. To cancel the drift there it would need the
  matcher's own bias, about `ā` times the observed rate. On the output poses the observed rate is enough
  (`output_exact`). The probe above puts `ā` at 9-16 scans.

## Lean (`improvements/lean`, `nix develop . --command lake build`, no `sorry`, standard axioms only)

- `Drift.Offset.cosAz_strictMono`, `tangential_lateral_shift_neg`, `crab_of_tangential`: with a tangential offset
  `δ > 0`, a forward step `D > 0` shifts every point beside the path sideways by `δ (c(x − D) − c(x)) < 0`
  (`c` = cosine of the azimuth), so a sideways least-squares fit on walls along the road is negative.
  `radial_forward_shift_neg`: a range offset makes the step longer or shorter in the same way.
- `Drift.BiasTransfer.rate_exact`, `transfer_exact`, `transfer_error`: the loop's rate `Σ u / Σ l` equals `b`; the
  corrected steps of another drive are exact; with a different rate `b'` the heading error is `(b' − b) L'`.
- `Drift.Compensation.inloop_rate`, `inloop_observed`, `inloop_cancels_iff`, `output_exact`: inside the loop the rate
  becomes `(β + c) / ā`, removing the observed rate there leaves `r (1 − 1/ā)`, and only `c = −β` cancels it.

Assumptions: planar motion, one scalar heading per step, a bias exactly proportional to step length, the map-age
model's fixed weights.

## How the rate is measured (no ground truth, cross-validated by recording day)

`calibrate.py` compares slam's poses with the loop-closed poses of the elevation run on the seven sequences with loops.
For steps from 0.3 to 1.5 m, it sums the heading turn that the pose graph added and divides by their length:

| Day | Loop sequences | Rate (mdeg/m) | Metres |
|---|---|---|---|
| A (2011-10-03) | 00, 02 | -0.983 | 8748 |
| C (2011-09-30) | 05, 06, 07, 08, 09 | -0.967 | 8879 |

Each sequence uses the rate of the other days only (`rates.txt`): -0.967 for 00-02, -0.983 for 04-10, -0.975 for
03. The two days agree to 0.016 mdeg/m, so the held-out rates are the rates. Steps above 1.5 m per frame keep their
heading because no loop has steps that fast. Disclosure: this cutoff was chosen for that reason, but the version
without a cutoff was also scored against ground truth before the choice was final. It ruins 01, a highway
(0.527 % to 0.793 %).

## Departure from the paper

The paper is odometry only. This adds a correction of the output headings, measured from the loops of other
recordings. slam itself is unchanged.

## Results (full 00-10, `tools/evaluate.py`, cross-validated)

The stack: slam with elevation 0.18° (its full run in [elevation](../elevation/)), then `yawbias.py`, then
`loopclose`, then `zerocrab.py`.

| Sequence | Paper | main (9eb89af) | combined (round 1) | + yaw bias | vs main | vs combined | r_err main | r_err combined | r_err + yaw bias |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 0.50 | 0.583 | 0.432 | 0.430 | -26.2 % | -0.5 % | 0.00220 | 0.00138 | 0.00137 |
| 01 | 0.82 | 0.930 | 0.523 | 0.527 | -43.4 % | +0.7 % | 0.00166 | 0.00123 | 0.00122 |
| 02 | 0.53 | 0.596 | 0.523 | 0.497 | -16.5 % | -4.9 % | 0.00192 | 0.00121 | 0.00110 |
| 03 | 0.68 | 0.813 | 0.639 | 0.666 | -18.0 % | +4.3 % | 0.00331 | 0.00305 | 0.00219 |
| 04 | 0.33 | 0.405 | 0.256 | 0.233 | -42.4 % | -8.9 % | 0.00147 | 0.00057 | 0.00090 |
| 05 | 0.32 | 0.326 | 0.169 | 0.171 | -47.7 % | +0.9 % | 0.00182 | 0.00074 | 0.00075 |
| 06 | 0.33 | 0.311 | 0.174 | 0.179 | -42.5 % | +2.7 % | 0.00139 | 0.00073 | 0.00077 |
| 07 | 0.33 | 0.378 | 0.275 | 0.275 | -27.2 % | +0.1 % | 0.00231 | 0.00148 | 0.00149 |
| 08 | 0.80 | 0.888 | 0.789 | 0.797 | -10.2 % | +1.0 % | 0.00254 | 0.00151 | 0.00153 |
| 09 | 0.55 | 0.579 | 0.450 | 0.441 | -23.8 % | -2.0 % | 0.00181 | 0.00111 | 0.00108 |
| 10 | 0.53 | 0.774 | 0.905 | 0.707 | -8.6 % | -21.8 % | 0.00250 | 0.00207 | 0.00155 |
| Mean of the 11 | 0.52 | 0.598 | 0.467 | 0.448 | -25.2 % | -4.1 % | | | |
| All segments (pooled) | 0.55 | 0.622 | 0.499 | 0.488 | -21.6 % | -2.2 % | | | |
| Rotation, pooled (deg/m) | 0.0015 | 0.0021 | 0.00128 | 0.00123 | -41.4 % | -4.0 % | | | |

t_err in %, r_err in deg/m. Every sequence is now better than main: 10, which round 1 left worse than main, goes from
0.905 % to 0.707 %. Rotation falls most where there is no loop: 03 0.00305 to 0.00219, 10 0.00207 to 0.00155. 04
gains in translation and loses in rotation: its highway drift is near zero, so removing the city rate over-turns it.
Before the crab removal, the yaw-bias step alone puts 10 at 0.497 %. The crab removal then raises 10 to 0.707 % because
10's ground truth itself heads 0.24° off the Velodyne x axis on straights, so the premise of zero crab fails there.

Stages (mean / pooled / rotation): yaw bias alone 0.568 / 0.602 / 0.00140; + loop closure 0.555 / 0.588 / 0.00123;
+ zero crab 0.448 / 0.488 / 0.00123. Loop closure accepts the same loops as before, plus one more in 09 (4 of 4).

Cost: `yawbias.py` takes under 1 s per sequence; `calibrate.py` under 10 s for all seven loop sequences. slam is not
rerun.

## What limits the rest (diagnostic, uses ground truth)

The ground truth is not consistent at the 0.1-0.7° level. On straights, the direction of ground truth's own steps,
in its own Velodyne frame, wanders by 0.19° (00) to 0.39° (08) between 200-frame chunks; slam's wanders by 0.07-0.10°.
After removing a smooth trend, ground truth's path direction disagrees with slam's by 0.10-0.73° rms per 50 frames,
its heading only by 0.01-0.28°: the positions wander. A trajectory that keeps ground truth's orientation and step
lengths and moves the way a car does (a constant mounting offset, plus the sideslip of a sensor 0.86 m ahead of the
rear axle, all fitted to ground truth) still scores mean 0.310 % and pooled 0.387 % (08 0.639 %, 02 0.435 %). slam's
own steps already follow that model: fitted to slam's poses, the sensor sits 0.86 m ahead of the axle too, and
projecting slam's steps onto the model gains nothing (pooled 0.485 % to 0.492 %).

## Reproduce

```sh
# from this branch, data in data/kitti/<seq>; loopclose built as in ../loop-closure/
python3 improvements/yaw-bias/calibrate.py improvements/elevation/poses improvements/loop-closure/poses > rates.txt
mkdir -p out/yb out/loops out/final
for s in 00 01 02 03 04 05 06 07 08 09 10; do
  python3 improvements/yaw-bias/yawbias.py improvements/elevation/poses/$s.txt out/yb/$s.txt $(awk -v s=$s '$1==s{print $2}' rates.txt)
  OMP_NUM_THREADS=4 build/loopclose/loopclose data/kitti/$s out/yb/$s.txt out/loops/$s.txt --log out/loops/$s.loops --elevation 0.18
  python3 improvements/zero-crab/zerocrab.py out/loops/$s.txt out/final/$s.txt
  python3 tools/evaluate.py --results out/final data/kitti/$s out/final/$s.txt
done
```

`rates.txt` here is the output of the first line. `poses/` holds the final poses of the table.

`analysis/` reruns the diagnostics (all but `speed2.py` read ground truth; set `KITTI=<data dir>` if the data is
elsewhere): `speed2.py '<poses dir>/{seq}.txt'` (crab per speed bin), `angles2.py '<poses dir>/{seq}.txt'` (step
direction per 200-frame chunk, slam and ground truth), `whichgt.py '<poses dir>/{seq}.txt'` (heading against path
direction) and `floor2.py` (the 0.387 % floor).
