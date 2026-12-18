# Yaw bias: remove the heading drift that loops measure

Based on: combined as round 1 left it (06a8f83: elevation, loop closure, zero crab). Two pose-file tools,
`calibrate.py` and `yawbias.py`. Nothing in `code/` changes. The step runs between slam and loop closure.

Terms: the *crab* is the constant angle between slam's straight steps and the Velodyne x axis (see
[zero-crab](../zero-crab/)). *Round 1* is the first set of improvements: elevation, loop-closure, zero-crab and
their combined stack.

## Idea

slam's heading drifts by a steady rate per metre: about -1 mdeg/m on city streets. Loop closure removes that drift
only where the car comes back. Sequences 01, 03, 04 and 10 have no loop. On 10 the drift stays, and round 1 left 10
worse than main (0.905 % against 0.774 %). The loops of the other recording days measure the rate without ground
truth. This step removes that measured rate from every sequence, loops or not.

## What we could and could not establish about the cause

The cause is not identified. The probes below ran on the round-1 screening slices (frames 0-999 of 00, 02, 05, 07,
08 and all of 04). They used temporary hooks in `code/main.cpp` that are not part of this PR, so they cannot be
rerun from this branch. Crab angles and matcher residuals use no ground truth. Heading drift on straights is
measured against ground truth.

- **The crab does not depend on speed.** On the slices, the crab of slam's straight steps is +0.27° to +0.32° in every
  speed bin from 0.3 to 3 m per frame. On the full poses, `analysis/speed2.py` gives +0.25° to +0.32°.
- **Played backwards, slam keeps the physical sign** of its crab, heading drift and pitch drift on all six slices.
  A bias that comes from the map behind the car would flip. A bias from a distortion fixed in the sensor frame keeps
  its sign. To first order in the step length it is proportional to the step, as in `Drift.Elevation`.
- **An extra tangential offset of the upper laser block moves the crab and the drift.** The upper block is the beams
  above -8.65°, which mostly hit walls. The same offset on the lower block, which mostly hits the ground, moves
  neither. `Drift.Offset` proves only the sign of the crab that such an offset causes. It says nothing about heading
  drift.
- **The data does not have such an offset.** Offsets of -3 to -14 cm lower the crab and the drift. But the matcher's
  rms point-to-plane residual rises at every step (00: 21.45 to 22.81 mm). The drift crosses zero near -6 cm and the
  crab near -14 cm. A real offset would lower the residual and zero both at one value. A range offset of ±3 cm, a map
  without small objects, and 300 instead of 100 samples per list do not change the drift either.
- **A correction inside slam does not work.** Turning each matched pose inside slam by the same rate barely changes
  the drift on straights (00: -0.94 to -0.86 mdeg/m; 02, 04, 05, 07, 08 move by 0.06-0.11). The matcher aligns each
  scan to its map of the last 100 scans, so it pulls the pose back. `Drift.Compensation` models the map as a weighted
  average of past poses (`Drift.MapAge`) with mean age `ā`. In that model a correction `c` inside the loop changes the
  drift rate by only `c / ā`. The probe puts `ā` at 9-16 scans. On the output poses the observed rate is enough. This choice, output poses over
  inside slam, was made from that ground-truth-scored screen; `Drift.Compensation` explains it afterwards.

## Lean (`improvements/lean`, `nix develop . --command lake build`, no `sorry`, standard axioms only)

- `Drift.Offset.cosAz_strictMono`, `tangential_lateral_shift_neg`, `crab_of_tangential`: with a tangential offset
  `δ > 0`, a forward step `D > 0` shifts every point beside the path sideways by `δ (c(x − D) − c(x)) < 0`
  (`c` = cosine of the azimuth), so a sideways least-squares fit on walls along the road is negative.
  `radial_forward_shift_neg`: a range offset makes the step longer or shorter in the same way.
- `Drift.BiasTransfer.rate_exact`, `transfer_exact`, `transfer_error`: if every step of the loop carries a heading
  error `b` per metre and the loop's true turns cancel, the loop's rate `Σ u / Σ l` equals `b`. If another drive has
  the same `b`, removing it gives that drive's true steps. With a different rate `b'` the heading error is
  `(b' − b) L'`. Whether two drives share `b` is a question for the data, see below.
- `Drift.Compensation.inloop_rate`, `inloop_observed`, `inloop_cancels_iff`, `output_exact`: inside the loop the rate
  becomes `(β + c) / ā`, removing the observed rate there leaves `r (1 − 1/ā)`, and only `c = −β` cancels it.

These are identities under their models. Assumptions: planar motion, one scalar heading per step, a bias exactly
proportional to step length, and fixed map weights.

## How the rate is measured (no ground truth, cross-validated by recording day)

`calibrate.py` compares slam's poses with the loop-closed poses of the elevation run on the seven sequences with
loops. For steps from 0.3 to 1.5 m, it sums the heading turn that the pose graph added and divides by their length:

| Day | Loop sequences | Rate (mdeg/m) | Metres |
|---|---|---|---|
| A (2011-10-03) | 00, 02 | -0.983 | 8748 |
| C (2011-09-30) | 05, 06, 07, 08, 09 | -0.967 | 8879 |

Each sequence uses the rate of the other days only (`rates.txt`): -0.967 for 00-02, -0.983 for 04-10, -0.975 for
03. The two day totals agree to 0.016 mdeg/m. The sequences vary much more: 00 -0.999, 02 -0.971, 05 -1.225,
06 -0.282, 07 -1.078, 08 -0.993, 09 -1.029. So a rate from other days is a prior for a drive, not its exact rate.
06 loses 2.7 % against round 1. The denominator is all metres of a sequence, not only the metres inside its loops,
so a sequence whose loops cover part of its path reads low. That may explain 06. Day B (03) has no loop, so its own
rate is never measured.

The step-length cutoff of 1.5 m per frame is a choice that saw ground truth, and it is not cross-validated. The
reason for it: the loop steps are almost all shorter (at most 3 % of the metres of 02, 06 and 09 are above 1.5 m,
up to 1.57 m). The version without a cutoff was scored against ground truth before the choice was final, and it
ruins 01, a highway (0.527 % to 0.793 %). With the cutoff, 01 is almost uncorrected (93 % of its metres are above
1.5 m), and 41 % of 04's metres are.

## Departure from the paper

The paper is odometry only. This adds a correction of the output headings, measured from the loops of other
recordings. slam itself is unchanged.

## Results (full 00-10, `tools/evaluate.py`)

The stack: slam with elevation 0.18° (its full run in [elevation](../elevation/)), then `yawbias.py`, then
`loopclose`, then `zerocrab.py`. The rate is cross-validated by day; the cutoff is not (see above).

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

t_err in %, r_err in deg/m. Every sequence is better than main. Against round 1, the rotation gain is broad: it
falls most where there is no loop (03 0.00305 to 0.00219, 10 0.00207 to 0.00155). 04's rotation rises (0.00057 to
0.00090): its highway drift is near zero, so the city rate over-turns it.

The translation gain is narrow. It comes from 10: the mean of the other ten moves from 0.423 % to 0.422 %. Six
sequences lose a little against round 1 (01, 03, 05, 06, 07, 08) and five gain. On 10, the yaw-bias step puts it at
0.497 % before the crab removal, and the crab removal raises it to 0.707 %: 10's ground truth itself heads 0.24° off
the Velodyne x axis on straights, so the premise of zero crab fails there.

Stages (mean / pooled / rotation): elevation alone 0.538 / 0.582 / 0.00183; + yaw bias 0.568 / 0.602 / 0.00140;
+ loop closure 0.555 / 0.588 / 0.00123; + zero crab 0.448 / 0.488 / 0.00123. On its own, the yaw bias makes
translation worse (00, 03, 04, 06, 07, 09 lose) while rotation improves. The heading drift and the crab partly cancel
on long segments, so removing one without the other costs translation.

Loop closure on the corrected poses accepts 78 of 81 candidates on 00 (round 1: 78 of 79), 40 of 54 on 02 (42 of
56), 34 of 34 on 08 (35 of 35), and 4 of 4 on 09 (3 of 4); 05, 06 and 07 are unchanged. Its acceptance gates were
changed once after a ground-truth score in round 1 (see [loop-closure](../loop-closure/)), so the loops that measure
the rate inherit that disclosure.

Cost: `yawbias.py` takes under 1 s per sequence; `calibrate.py` under 10 s for all seven loop sequences. slam is not
rerun.

## What limits the rest (diagnostic, uses ground truth)

Ground truth is not consistent at the 0.1-0.7° level. On straights, the direction of ground truth's own steps, in
its own Velodyne frame, wanders by 0.19° (00) to 0.39° (08) between 200-frame chunks; slam's wanders by 0.07-0.10°
(`analysis/angles2.py`). After removing a smooth trend, ground truth's path direction disagrees with slam's by
0.10-0.73° rms per 50 frames, its heading only by 0.01-0.28° (`analysis/whichgt.py`): the positions wander more than
the headings.

`analysis/floor2.py` builds a reference trajectory from ground truth: its orientation and step lengths, a constant
mounting angle, and the sideslip of a sensor `L` metres ahead of the rear axle. The angle and `L` are fitted to
ground truth per sequence (`L` is +0.78 to +0.94 m on the city sequences, +0.61 m on 01 and -1.77 m on 04, both highways). It scores mean 0.310 % and pooled
0.387 % (08 0.639 %, 02 0.435 %). This is a reference, not a bound: it shows that one simple car model on top of
ground truth's own orientation does not get below 0.39 %. It cannot tell whether ground truth's positions are
inconsistent or the model is too simple, and it does not prove that no method can score lower.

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
elsewhere; `floor2.py` also reads the calibration through `kitti-results/9eb89af`): `speed2.py '<poses dir>/{seq}.txt'`
(crab per speed bin), `angles2.py '<poses dir>/{seq}.txt'` (step direction per 200-frame chunk, slam and ground
truth), `whichgt.py '<poses dir>/{seq}.txt'` (heading against path direction) and `floor2.py` (the 0.387 % reference).
