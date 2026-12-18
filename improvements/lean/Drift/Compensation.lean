import Drift.MapAge

/-!
# Where a drift correction has to go: on the output, not inside the matching loop

What is proven, in the map-age model of `Drift.MapAge` (each scan's error is the weighted mean
of its map's errors plus the matcher's bias `β`; the map has mean age `ā`, and the drift rate per
scan is `r = β / ā`).

- `inloop_rate`: adding a correction `c` to every matched pose inside slam (so it also enters
  the map) changes the bias to `β + c`, and the drift rate becomes `(β + c) / ā`. Removing the
  observed rate `r` this way (`c = −r`) leaves `r (1 − 1/ā)`: with a map whose mean age is a
  dozen scans, most of the drift stays.
- `inloop_cancels_iff`: inside the loop the drift is gone only for `c = −β = −r ā`, which needs
  the matcher's own bias, not the rate one measures on the output.
- `output_exact`: subtracting `r k` from the output poses, after slam, leaves the constant
  offset and no drift.

Modelling assumptions: those of `Drift.MapAge` (scalar error, constant bias, fixed nonnegative
weights summing to 1, linear error growth).
-/

namespace Drift.Compensation

open Drift.MapAge

variable {m : ℕ}

theorem inloop_rate (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (hpos : ∀ j, 0 ≤ w j) (β c r e₀ : ℝ) :
    (∀ k, m ≤ k → Recurs w (β + c) (fun k => r * k + e₀) k) ↔ r = (β + c) / meanAge w :=
  drift_rate w hw hpos (β + c) r e₀

/-- Correcting inside the loop by the observed rate `r = β / ā` leaves the rate `r (1 − 1/ā)`. -/
theorem inloop_observed (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (hpos : ∀ j, 0 ≤ w j) (β : ℝ) :
    (β + -(β / meanAge w)) / meanAge w = β / meanAge w * (1 - 1 / meanAge w) := by
  have ha : meanAge w ≠ 0 := by linarith [one_le_meanAge w hw hpos]
  field_simp
  ring

theorem inloop_cancels_iff (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (hpos : ∀ j, 0 ≤ w j)
    (β c e₀ : ℝ) :
    (∀ k, m ≤ k → Recurs w (β + c) (fun k => 0 * k + e₀) k) ↔ c = -β := by
  rw [inloop_rate w hw hpos β c 0 e₀]
  have ha : meanAge w ≠ 0 := by linarith [one_le_meanAge w hw hpos]
  constructor
  · intro h
    have := (eq_div_iff ha).mp h.symm.symm
    linarith [show β + c = 0 by rw [eq_div_iff ha] at h; linarith]
  · intro h; rw [h]; simp

/-- Removing the observed rate from the output leaves only the constant offset. -/
theorem output_exact (r e₀ : ℝ) (k : ℕ) : (r * k + e₀) - r * k = e₀ := by ring

end Drift.Compensation
