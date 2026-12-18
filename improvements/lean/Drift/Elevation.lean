import Mathlib

/-!
# Elevation bias gives a constant pitch drift per metre

What is proven. Work in the vertical plane along the direction of travel. The map holds
ground heights at forward offsets `xᵢ` from the current sensor. With a beam-elevation error
of slope `d`, the ground seen from two poses `D` apart differs by
`z_map,i − z_cur,i = d D sgn(xᵢ)` (the error cone seen from two apexes; exact when
`|xᵢ| ≥ D`). The matcher fits pitch `θ` and height `c` by least squares,
`F(θ, c) = Σᵢ (θ xᵢ + c − d D sgn xᵢ)²`.

If the samples are balanced (`Σ xᵢ = 0`, `Σ sgn xᵢ = 0`) and not all at `x = 0`
(`Σ xᵢ² > 0`), then `θ* = d D Σ|xᵢ| / Σ xᵢ²`, `c* = 0` minimizes `F`: in fact
`F(θ, c) = F(θ*, 0) + Σ ((θ − θ*) xᵢ + c)²`. Dividing by the step, `θ*/D = d Σ|xᵢ| / Σ xᵢ²`
does not depend on `D`: the pitch error per metre travelled is the same at any speed and has
the sign of `d`.

Modelling assumptions. Linearized (small-angle) pitch, the sgn model of the height
difference stated above, equal weights, a finite sample set indexed by `ι`.
-/

namespace Drift.Elevation

open Finset

variable {ι : Type*} [Fintype ι]

/-- Least-squares cost of pitch `θ`, height `c`. -/
noncomputable def F (x : ι → ℝ) (d D θ c : ℝ) : ℝ :=
  ∑ i, (θ * x i + c - d * D * Real.sign (x i)) ^ 2

/-- The fitted pitch. -/
noncomputable def θstar (x : ι → ℝ) (d D : ℝ) : ℝ := d * D * (∑ i, |x i|) / ∑ i, x i ^ 2

lemma sign_mul_self (a : ℝ) : Real.sign a * a = |a| := by
  rcases lt_trichotomy a 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]; ring
  · simp [h]
  · rw [Real.sign_of_pos h, abs_of_pos h]; ring

theorem F_eq (x : ι → ℝ) (d D θ c : ℝ) (hx : ∑ i, x i = 0) (hs : ∑ i, Real.sign (x i) = 0)
    (hpos : 0 < ∑ i, x i ^ 2) :
    F x d D θ c = F x d D (θstar x d D) 0 + ∑ i, ((θ - θstar x d D) * x i + c) ^ 2 := by
  set T := θstar x d D
  set a := d * D
  -- residual of the fit, `rᵢ = T xᵢ − a sgn xᵢ`
  have hres_sum : ∑ i, (T * x i - a * Real.sign (x i)) = 0 := by
    rw [sum_sub_distrib, ← mul_sum, ← mul_sum, hx, hs]; ring
  have hres_x : ∑ i, x i * (T * x i - a * Real.sign (x i)) = 0 := by
    have : ∀ i, x i * (T * x i - a * Real.sign (x i)) = T * x i ^ 2 - a * |x i| := by
      intro i; rw [← sign_mul_self]; ring
    rw [sum_congr rfl fun i _ => this i, sum_sub_distrib, ← mul_sum, ← mul_sum]
    simp only [T, θstar, a]
    field_simp
    ring
  have hsplit : ∀ i, (θ * x i + c - a * Real.sign (x i)) ^ 2
      = (T * x i + 0 - a * Real.sign (x i)) ^ 2 + ((θ - T) * x i + c) ^ 2
        + 2 * (θ - T) * (x i * (T * x i - a * Real.sign (x i)))
        + 2 * c * (T * x i - a * Real.sign (x i)) := by
    intro i; ring
  simp only [F]
  rw [sum_congr rfl fun i _ => hsplit i, sum_add_distrib, sum_add_distrib, sum_add_distrib,
    ← mul_sum, ← mul_sum, hres_sum, hres_x]
  ring

/-- `(θ*, 0)` minimizes the least-squares cost. -/
theorem θstar_minimizes (x : ι → ℝ) (d D θ c : ℝ) (hx : ∑ i, x i = 0)
    (hs : ∑ i, Real.sign (x i) = 0) (hpos : 0 < ∑ i, x i ^ 2) :
    F x d D (θstar x d D) 0 ≤ F x d D θ c := by
  rw [F_eq x d D θ c hx hs hpos]
  have : 0 ≤ ∑ i, ((θ - θstar x d D) * x i + c) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  linarith

/-- Pitch error per metre does not depend on the step `D`. -/
theorem θstar_per_metre (x : ι → ℝ) (d D : ℝ) (hD : D ≠ 0) :
    θstar x d D / D = d * (∑ i, |x i|) / ∑ i, x i ^ 2 := by
  simp only [θstar]
  by_cases h : ∑ i, x i ^ 2 = 0
  · simp [h]
  · field_simp

/-- The pitch drift has the sign of `d` (for a nonempty, non-degenerate sample). -/
theorem θstar_per_metre_pos (x : ι → ℝ) (d : ℝ) (hd : 0 < d) (hpos : 0 < ∑ i, x i ^ 2) :
    0 < d * (∑ i, |x i|) / ∑ i, x i ^ 2 := by
  have h0 : 0 ≤ ∑ i, |x i| := sum_nonneg fun i _ => abs_nonneg _
  rcases h0.lt_or_eq with h | h
  · exact div_pos (mul_pos hd h) hpos
  · have hz := (sum_eq_zero_iff_of_nonneg fun i _ => abs_nonneg (x i)).mp h.symm
    have : ∑ i, x i ^ 2 = 0 := sum_eq_zero fun i hi => by simp [abs_eq_zero.mp (hz i hi)]
    linarith

end Drift.Elevation
