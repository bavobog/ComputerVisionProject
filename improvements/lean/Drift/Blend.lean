import Mathlib

/-!
# Quadratic prior: blending a measurement with a prior

What is proven. For information `I > 0` on a measurement `m` and weight `w ≥ 0` on a prior
`k`, the cost `I (y − m)² + w (y − k)²` is minimized at `y* = (I m + w k) / (I + w)`; in fact
the cost at any `y` exceeds the cost at `y*` by exactly `(I + w)(y − y*)²`. If `m` and `k`
carry biases `b_m` and `b_k`, the minimizer shifts by `(I b_m + w b_k) / (I + w)`: the bias of
the blend is the same weighted average of the input biases.

Modelling assumptions. Scalar quantities, quadratic costs, deterministic biases (the
minimizer is linear in its inputs, so the same holds for expected biases).
-/

namespace Drift.Blend

/-- The blended cost. -/
def cost (I w m k y : ℝ) : ℝ := I * (y - m) ^ 2 + w * (y - k) ^ 2

/-- The blended estimate. -/
noncomputable def blend (I w m k : ℝ) : ℝ := (I * m + w * k) / (I + w)

theorem cost_eq (I w m k y : ℝ) (hI : 0 < I) (hw : 0 ≤ w) :
    cost I w m k y = cost I w m k (blend I w m k) + (I + w) * (y - blend I w m k) ^ 2 := by
  have h : I + w ≠ 0 := by linarith
  simp only [cost, blend]
  field_simp
  ring

/-- `y*` minimizes the cost. -/
theorem blend_minimizes (I w m k y : ℝ) (hI : 0 < I) (hw : 0 ≤ w) :
    cost I w m k (blend I w m k) ≤ cost I w m k y := by
  rw [cost_eq I w m k y hI hw]
  have : 0 ≤ (I + w) * (y - blend I w m k) ^ 2 := by positivity
  linarith

/-- Bias of the blend: the same weighted average of the input biases. -/
theorem blend_bias (I w m k bm bk : ℝ) (hI : 0 < I) (hw : 0 ≤ w) :
    blend I w (m + bm) (k + bk) - blend I w m k = (I * bm + w * bk) / (I + w) := by
  have h : I + w ≠ 0 := by linarith
  simp only [blend]
  field_simp
  ring

end Drift.Blend
