import Mathlib

/-!
# Loops measure the heading drift per metre, and the measurement carries to roads without loops

What is proven. Odometry reports heading steps `uᵢ = vᵢ + b lᵢ`: the true step `vᵢ` plus a bias
`b` per metre of the step length `lᵢ`. That is what a static sensor-frame distortion gives: a
bias linear in the displacement, the same rate at any speed. On a closed loop the true steps
sum to zero (`Σ vᵢ = 0`).

- `rate_exact`: the loop's measured rate `b̂ = Σ uᵢ / Σ lᵢ` equals `b` exactly.
- `transfer_exact`: on another drive with the same bias, `u'ⱼ − b̂ l'ⱼ = v'ⱼ` for every step:
  the corrected steps are the true steps, with no loop on that drive.
- `transfer_error`: if the other drive's rate is `b'` instead, every corrected step is off by
  `(b' − b̂) l'ⱼ`, so the heading error after a path of length `L'` is `(b' − b̂) L'`: the
  correction removes the part of the drift the two drives share and leaves their difference.

Modelling assumptions. Scalar heading steps, a bias exactly proportional to step length, a loop
known to be closed, and `Σ lᵢ > 0`.
-/

namespace Drift.BiasTransfer

open Finset

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- The drift rate a closed loop reports. -/
noncomputable def rate (u l : ι → ℝ) : ℝ := (∑ i, u i) / ∑ i, l i

theorem rate_exact (v l : ι → ℝ) (b : ℝ) (hloop : ∑ i, v i = 0) (hl : 0 < ∑ i, l i) :
    rate (fun i => v i + b * l i) l = b := by
  unfold rate
  rw [sum_add_distrib, hloop, zero_add, ← mul_sum]
  field_simp

omit [Fintype κ] in
theorem transfer_exact (v l : ι → ℝ) (b : ℝ) (hloop : ∑ i, v i = 0) (hl : 0 < ∑ i, l i)
    (v' l' : κ → ℝ) (j : κ) :
    (v' j + b * l' j) - rate (fun i => v i + b * l i) l * l' j = v' j := by
  rw [rate_exact v l b hloop hl]; ring

theorem transfer_error (v l : ι → ℝ) (b b' : ℝ) (hloop : ∑ i, v i = 0) (hl : 0 < ∑ i, l i)
    (v' l' : κ → ℝ) :
    ∑ j, ((v' j + b' * l' j) - rate (fun i => v i + b * l i) l * l' j - v' j)
      = (b' - b) * ∑ j, l' j := by
  rw [rate_exact v l b hloop hl, mul_sum]
  exact sum_congr rfl fun j _ => by ring

end Drift.BiasTransfer
