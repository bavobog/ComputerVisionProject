import Mathlib

/-!
# A loop closure removes a constant bias

What is proven. Measured odometry steps are `uᵢ = vᵢ + b` (one coordinate, `n > 0` steps),
where the true steps `vᵢ` close a loop (`Σ vᵢ = 0`) and `b` is a constant per-step bias. The
least-squares correction `min Σ (xᵢ − uᵢ)²` subject to the loop constraint `Σ xᵢ = 0` is
solved by `xᵢ = uᵢ − (Σ u) / n`: it is feasible and no feasible `x` has a smaller cost. That
solution equals the true steps `vᵢ` exactly, so the bias is removed completely.

Modelling assumptions. Scalar steps (apply per coordinate), equal weights, a bias that is
the same on every step, and an exactly known loop closure.
-/

namespace Drift.LoopClosure

open Finset

variable {n : ℕ}

/-- The constrained least-squares solution. -/
noncomputable def corrected (u : Fin n → ℝ) : Fin n → ℝ := fun i => u i - (∑ j, u j) / n

theorem corrected_feasible (hn : 0 < n) (u : Fin n → ℝ) : ∑ i, corrected u i = 0 := by
  have : (n : ℝ) ≠ 0 := by positivity
  simp only [corrected, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- `corrected u` minimizes `Σ (xᵢ − uᵢ)²` over all `x` with `Σ xᵢ = 0`. -/
theorem corrected_minimizes (hn : 0 < n) (u x : Fin n → ℝ) (hx : ∑ i, x i = 0) :
    ∑ i, (corrected u i - u i) ^ 2 ≤ ∑ i, (x i - u i) ^ 2 := by
  set S := (∑ j, u j) / n
  have hsplit : ∀ i, (x i - u i) ^ 2
      = (x i - corrected u i) ^ 2 + (corrected u i - u i) ^ 2 - 2 * S * (x i - corrected u i) := by
    intro i; simp only [corrected, S]; ring
  have hcross : ∑ i, (x i - corrected u i) = 0 := by
    rw [sum_sub_distrib, hx, corrected_feasible hn, sub_zero]
  rw [sum_congr rfl fun i _ => hsplit i, sum_sub_distrib, sum_add_distrib, ← mul_sum, hcross,
    mul_zero, sub_zero]
  have : 0 ≤ ∑ i, (x i - corrected u i) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  linarith

/-- The correction recovers the true steps exactly. -/
theorem corrected_eq_true (hn : 0 < n) (v : Fin n → ℝ) (hv : ∑ i, v i = 0) (b : ℝ) :
    corrected (fun i => v i + b) = v := by
  have : (n : ℝ) ≠ 0 := by positivity
  funext i
  simp only [corrected, sum_add_distrib, hv, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul, zero_add]
  field_simp
  ring

end Drift.LoopClosure
