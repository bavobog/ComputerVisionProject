import Mathlib

/-!
# A metric offset in the scan turns forward motion into a sideways or a longer step

What is proven. Work in the horizontal plane, sensor frame, `x` forward. A static point sits at
`(x, y)` with `y ≠ 0` (beside the path). The sensor reports it shifted by a fixed distance along
a direction that turns with the beam: `δ` along the counter-clockwise tangent `(-sin φ, cos φ)`
(a tangential offset) or `ρ` along the beam `(cos φ, sin φ)` (a range offset), where `φ` is the
point's azimuth. After the sensor moves `D > 0` forward, the same point sits at `(x − D, y)`,
its azimuth has changed, and so has the reported shift. The difference is what the matcher sees
on top of the true motion:

- `tangential_lateral_shift_neg`: the sideways (`y`) part of the change is
  `δ (c(x − D) − c(x))`, with `c(u) = u / √(u² + y²)` the cosine of the azimuth. It has the sign
  of `−δ` for every such point, on either side of the path.
- `lateral_fit_neg`: so a least-squares sideways fit to walls along the road (normals `±y`)
  returns a shift of the scene with the sign of `−δ`, and the matcher puts the car the other
  way: a crab with the sign of `δ`, on every step, whatever the scene.
- `radial_forward_shift_neg`: the forward (`x`) part of the change for a range offset is
  `ρ (c(x − D) − c(x))`, of the sign of `−ρ`: every point seems to fall back further, and the
  step comes out longer (`ρ > 0`) or shorter (`ρ < 0`).

The key fact is `cosAz_strictMono`: `c` is strictly increasing when `y ≠ 0`.

Modelling assumptions. A pure translation `D` along `x` between the two scans, the same offset
on every point, a lateral least-squares fit with equal weights and normals `±y`.
-/

namespace Drift.Offset

open Finset Real

/-- The cosine of the azimuth of a point `u` ahead and `y` to the side. -/
noncomputable def cosAz (y u : ℝ) : ℝ := u / √(u ^ 2 + y ^ 2)

lemma den_pos {y : ℝ} (hy : y ≠ 0) (u : ℝ) : 0 < √(u ^ 2 + y ^ 2) := by
  apply Real.sqrt_pos.mpr; positivity

lemma cosAz_neg (y u : ℝ) : cosAz y (-u) = -cosAz y u := by
  simp [cosAz, neg_div]

lemma cosAz_sq {y : ℝ} (hy : y ≠ 0) (u : ℝ) : cosAz y u ^ 2 = 1 - y ^ 2 / (u ^ 2 + y ^ 2) := by
  have h : 0 < u ^ 2 + y ^ 2 := by positivity
  simp only [cosAz, div_pow, Real.sq_sqrt h.le]
  field_simp
  ring

/-- On `[0, ∞)`, `c` grows with `u`. -/
lemma cosAz_lt_of_nonneg {y : ℝ} (hy : y ≠ 0) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    cosAz y a < cosAz y b := by
  have h0a : 0 ≤ cosAz y a := div_nonneg ha (Real.sqrt_nonneg _)
  have h0b : 0 ≤ cosAz y b := div_nonneg (ha.trans hab.le) (Real.sqrt_nonneg _)
  have hy2 : 0 < y ^ 2 := by positivity
  have hsq : cosAz y a ^ 2 < cosAz y b ^ 2 := by
    rw [cosAz_sq hy, cosAz_sq hy]
    have hlt : a ^ 2 + y ^ 2 < b ^ 2 + y ^ 2 := by nlinarith
    have : y ^ 2 / (b ^ 2 + y ^ 2) < y ^ 2 / (a ^ 2 + y ^ 2) :=
      div_lt_div_of_pos_left hy2 (by positivity) hlt
    linarith
  exact lt_of_pow_lt_pow_left₀ 2 h0b hsq

/-- `c` is strictly increasing when the point is off the path. -/
theorem cosAz_strictMono {y : ℝ} (hy : y ≠ 0) : StrictMono (cosAz y) := by
  intro a b hab
  rcases le_or_gt 0 a with ha | ha
  · exact cosAz_lt_of_nonneg hy ha hab
  rcases le_or_gt b 0 with hb | hb
  · -- both nonpositive: reflect
    have := cosAz_lt_of_nonneg hy (neg_nonneg.mpr hb) (neg_lt_neg hab)
    rw [cosAz_neg, cosAz_neg] at this
    linarith
  · have h1 : cosAz y a < 0 := div_neg_of_neg_of_pos ha (den_pos hy a)
    have h2 : 0 < cosAz y b := div_pos hb (den_pos hy b)
    linarith

/-- Change of the sideways part of a tangential offset `δ` when the sensor moves `D` forward. -/
noncomputable def tangentialLateralShift (δ D x y : ℝ) : ℝ := δ * (cosAz y (x - D) - cosAz y x)

theorem tangential_lateral_shift_neg {δ D x y : ℝ} (hδ : 0 < δ) (hD : 0 < D) (hy : y ≠ 0) :
    tangentialLateralShift δ D x y < 0 := by
  have := cosAz_strictMono hy (show x - D < x by linarith)
  unfold tangentialLateralShift
  nlinarith

/-- A least-squares sideways fit to wall points with normals `±y` returns the mean of their
sideways shifts; if every shift is negative, so is the fit. -/
theorem lateral_fit_neg {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (g : ι → ℝ)
    (hg : ∀ i ∈ s, g i < 0) : (∑ i ∈ s, g i) / s.card < 0 :=
  div_neg_of_neg_of_pos (sum_neg hg hs) (by exact_mod_cast hs.card_pos)

/-- With a tangential offset `δ > 0`, the sideways fit over any nonempty set of wall points
beside the path is negative: the scene seems to slide right, the car seems to crab left. -/
theorem crab_of_tangential {ι : Type*} (s : Finset ι) (hs : s.Nonempty) {δ D : ℝ} (hδ : 0 < δ)
    (hD : 0 < D) (x y : ι → ℝ) (hy : ∀ i ∈ s, y i ≠ 0) :
    (∑ i ∈ s, tangentialLateralShift δ D (x i) (y i)) / s.card < 0 :=
  lateral_fit_neg s hs _ fun i hi => tangential_lateral_shift_neg hδ hD (hy i hi)

/-- Change of the forward part of a range offset `ρ` when the sensor moves `D` forward. -/
noncomputable def radialForwardShift (ρ D x y : ℝ) : ℝ := ρ * (cosAz y (x - D) - cosAz y x)

theorem radial_forward_shift_neg {ρ D x y : ℝ} (hρ : 0 < ρ) (hD : 0 < D) (hy : y ≠ 0) :
    radialForwardShift ρ D x y < 0 := by
  have := cosAz_strictMono hy (show x - D < x by linarith)
  unfold radialForwardShift
  nlinarith

/-- Flipping the offset flips the shift: the sign is the offset's, not the scene's. -/
theorem shift_odd (δ D x y : ℝ) :
    tangentialLateralShift (-δ) D x y = -tangentialLateralShift δ D x y := by
  unfold tangentialLateralShift; ring

end Drift.Offset
