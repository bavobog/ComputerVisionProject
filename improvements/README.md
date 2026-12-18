# Improvements over the paper reproduction

main stays the faithful reproduction of the paper. Each folder here holds one change on top of it: a README with
the idea, the Lean statements it rests on, the departure from the paper and a full 00-10 run scored with
`tools/evaluate.py`; a patch or code; and the poses of that run. `lean/` is the Lean 4 + Mathlib project with the
proofs (`nix develop . --command lake build` inside it).

Best first. t_err in %, rotation in deg/m, all over KITTI 00-10. "CV" means every parameter fitted on ground truth
was cross-validated by recording day.

| Improvement | Based on | Mean t_err | Pooled t_err | Pooled rotation | vs main (pooled t / r) | CV |
|---|---|---|---|---|---|---|
| [combined](combined/) | elevation + yaw-bias + loop-closure + zero-crab (crab-whole) | 0.441 | 0.485 | 0.0012 | -22.1 % / -41.4 % | elevation and rate held out by day; cutoff and `--whole` saw ground-truth scores (causal crab: 0.448 / 0.488) |
| [crab-whole](crab-whole/) | yaw-bias | 0.441 | 0.485 | 0.0012 | -22.1 % / -41.4 % | as yaw-bias; the crab is not fitted, but `--whole` was chosen after ground-truth scores |
| [yaw-bias](yaw-bias/) | combined, round 1 | 0.448 | 0.488 | 0.0012 | -21.6 % / -41.4 % | rate held out by day; the 1.5 m/frame cutoff saw a ground-truth score and is not cross-validated |
| combined, round 1 (06a8f83) | elevation + loop-closure + zero-crab | 0.467 | 0.499 | 0.0013 | -19.8 % / -39.0 % | elevation by day; one loop gate saw a ground-truth score |
| [elevation](elevation/) | main | 0.538 | 0.582 | 0.0018 | -6.5 % / -12.7 % | yes (by day) |
| [loop-closure](loop-closure/) | elevation | 0.556 | 0.587 | 0.0013 | -5.6 % / -38.8 % | none fitted; one gate change saw a ground-truth score (see its README) |
| [zero-crab](zero-crab/) | elevation | 0.524 | 0.611 | 0.0018 | -1.8 % / -12.7 % | no parameter fitted on ground truth |
| main (9eb89af) | | 0.598 | 0.622 | 0.0021 | | |
| Paper, Table I | | 0.52 | 0.55 | 0.0015 | | |

A reference trajectory built from ground truth's own orientation and step lengths with a simple car model scores
pooled 0.387 % (see [yaw-bias](yaw-bias/#what-limits-the-rest-diagnostic-uses-ground-truth)). It is not a bound,
but it shows how little room the metric leaves at this level.
