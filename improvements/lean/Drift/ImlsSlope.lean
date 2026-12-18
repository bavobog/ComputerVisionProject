import Mathlib

/-!
# Slope of the IMLS distance along a direction

What is proven. Take finitely many map points `pᵢ` in a real inner product space (e.g. ℝ³),
a kernel width `h ≠ 0` and a fixed normal `n`. The IMLS surface uses Gaussian weights
`wᵢ(x) = exp(−‖x − pᵢ‖² / h²)`, their sum `W(x)`, the weighted centroid
`c(x) = Σ wᵢ(x) pᵢ / W(x)`, and the signed distance `I(x) = ⟨n, x − c(x)⟩`.

For every point `x` and direction `v`, the function `t ↦ I(x + t v)` is differentiable at
`t = 0` with derivative

  `⟨n, v⟩ − (2 / h²) nᵀ C v`,   where `C = Σᵢ (wᵢ / W) (pᵢ − c)(pᵢ − c)ᵀ` at `x`.

The bilinear form `nᵀ C v` is written out as `Σᵢ (wᵢ/W) ⟨n, pᵢ − c⟩ ⟨pᵢ − c, v⟩`. So moving
along `v` changes the IMLS distance by the ideal plane slope `⟨n, v⟩` minus a correction
proportional to the weighted covariance of the neighbourhood in the `(n, v)` directions,
scaled by `2/h²`.

Modelling assumptions. The normal `n` is held fixed (not recomputed at `x + t v`), as in
IMLS-SLAM where normals are attached to map points and the query uses one normal; the point
set is finite and nonempty. No unit length of `n` or `v` is needed.
-/

namespace Drift.ImlsSlope

open Finset
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Gaussian weight of point `i` at `y`. -/
noncomputable def weight (p : ι → E) (h : ℝ) (i : ι) (y : E) : ℝ :=
  Real.exp (-‖y - p i‖ ^ 2 / h ^ 2)

/-- Total weight. -/
noncomputable def W (p : ι → E) (h : ℝ) (y : E) : ℝ := ∑ i, weight p h i y

/-- Weighted centroid. -/
noncomputable def centroid (p : ι → E) (h : ℝ) (y : E) : E :=
  (W p h y)⁻¹ • ∑ i, weight p h i y • p i

/-- IMLS signed distance with a fixed normal `n`. -/
noncomputable def imls (p : ι → E) (h : ℝ) (n y : E) : ℝ := ⟪n, y - centroid p h y⟫

/-- `nᵀ C v` for the weighted covariance `C` of the points at `x`. -/
noncomputable def covForm (p : ι → E) (h : ℝ) (x n v : E) : ℝ :=
  ∑ i, (weight p h i x / W p h x) *
    (⟪n, p i - centroid p h x⟫ * ⟪p i - centroid p h x, v⟫)

omit [InnerProductSpace ℝ E] in
lemma W_pos (p : ι → E) (h : ℝ) (y : E) : 0 < W p h y :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

omit [Fintype ι] [Nonempty ι] in
lemma hasDerivAt_weight (p : ι → E) (h : ℝ) (x v : E) (i : ι) :
    HasDerivAt (fun t : ℝ => weight p h i (x + t • v))
      (weight p h i x * (-(2 * ⟪x - p i, v⟫) / h ^ 2)) 0 := by
  have hf : HasDerivAt (fun t : ℝ => x + t • v - p i) v 0 := by
    simpa using (((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x).sub_const (p i)
  have := ((hf.norm_sq).neg.div_const (h ^ 2)).exp
  convert this using 1
  · funext t; simp [weight]
  · simp [weight]

omit [Nonempty ι] in
/-- The IMLS distance along `x + t v`, written with scalar sums. -/
lemma imls_line (p : ι → E) (h : ℝ) (n x v : E) :
    (fun t : ℝ => imls p h n (x + t • v)) = fun t =>
      ⟪n, x⟫ + t * ⟪n, v⟫ -
        (∑ i, weight p h i (x + t • v) * ⟪n, p i⟫) / ∑ i, weight p h i (x + t • v) := by
  funext t
  simp only [imls, centroid, W, inner_sub_right, inner_add_right, inner_smul_right, inner_sum]
  rw [div_eq_inv_mul]

omit [Nonempty ι] in
/-- The scalar identity behind `hasDerivAt_imls`: quotient rule on the weighted mean of `a`
equals the weighted covariance of `a` and `q`. -/
lemma slope_algebra (w a q : ι → ℝ) (xv nv h : ℝ) (hh : h ≠ 0) (hW : ∑ i, w i ≠ 0) :
    nv - 2 / h ^ 2 * ∑ i, w i / (∑ j, w j) *
        ((a i - (∑ j, w j * a j) / ∑ j, w j) * (q i - (∑ j, w j * q j) / ∑ j, w j))
      = nv - ((∑ i, w i * (-(2 * (xv - q i)) / h ^ 2) * a i) * (∑ i, w i)
          - (∑ i, w i * a i) * ∑ i, w i * (-(2 * (xv - q i)) / h ^ 2)) / (∑ i, w i) ^ 2 := by
  have e1 : ∀ i, w i / (∑ j, w j) *
        ((a i - (∑ j, w j * a j) / ∑ j, w j) * (q i - (∑ j, w j * q j) / ∑ j, w j))
      = (∑ j, w j)⁻¹ * (w i * a i * q i)
        - ((∑ j, w j * a j) / (∑ j, w j) / (∑ j, w j)) * (w i * q i)
        - ((∑ j, w j * q j) / (∑ j, w j) / (∑ j, w j)) * (w i * a i)
        + ((∑ j, w j * a j) / (∑ j, w j) * ((∑ j, w j * q j) / ∑ j, w j) / ∑ j, w j) * w i := by
    intro i; field_simp; ring
  have e2 : ∀ i, w i * (-(2 * (xv - q i)) / h ^ 2) * a i
      = (2 / h ^ 2) * (w i * a i * q i) - (2 * xv / h ^ 2) * (w i * a i) := by
    intro i; ring
  have e3 : ∀ i, w i * (-(2 * (xv - q i)) / h ^ 2)
      = (2 / h ^ 2) * (w i * q i) - (2 * xv / h ^ 2) * w i := by
    intro i; ring
  rw [sum_congr rfl fun i _ => e1 i, sum_congr rfl fun i _ => e2 i,
    sum_congr rfl fun i _ => e3 i]
  simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum]
  field_simp
  ring

/-- The derivative of the IMLS distance along `v` at `x`. -/
theorem hasDerivAt_imls (p : ι → E) (h : ℝ) (hh : h ≠ 0) (n x v : E) :
    HasDerivAt (fun t : ℝ => imls p h n (x + t • v))
      (⟪n, v⟫ - (2 / h ^ 2) * covForm p h x n v) 0 := by
  rw [imls_line]
  have hnum := HasDerivAt.fun_sum (u := univ)
    (fun i _ => (hasDerivAt_weight p h x v i).mul_const ⟪n, p i⟫)
  have hden := HasDerivAt.fun_sum (u := univ) (fun i _ => hasDerivAt_weight p h x v i)
  have hW : (∑ i, weight p h i (x + (0 : ℝ) • v)) ≠ 0 := by
    simpa [W] using (W_pos p h x).ne'
  have hlin : HasDerivAt (fun t : ℝ => ⟪n, x⟫ + t * ⟪n, v⟫) ⟪n, v⟫ 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const ⟪n, v⟫).const_add ⟪n, x⟫
  have hall := hlin.sub (hnum.div hden hW)
  convert hall using 1
  simp only [zero_smul, add_zero]
  have hcn : ⟪n, centroid p h x⟫ = (∑ i, weight p h i x * ⟪n, p i⟫) / ∑ i, weight p h i x := by
    simp only [centroid, W, inner_smul_right, inner_sum]
    rw [div_eq_inv_mul]
  have hcv : ⟪centroid p h x, v⟫ = (∑ i, weight p h i x * ⟪p i, v⟫) / ∑ i, weight p h i x := by
    simp only [centroid, W, real_inner_smul_left, sum_inner]
    rw [div_eq_inv_mul]
  simp only [covForm, inner_sub_left, inner_sub_right, hcn, hcv, W]
  exact slope_algebra _ _ _ _ _ _ hh (by simpa [W] using (W_pos p h x).ne')

end Drift.ImlsSlope
