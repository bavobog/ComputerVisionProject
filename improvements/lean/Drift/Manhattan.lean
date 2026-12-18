import Mathlib

/-!
# Manhattan yaw: the dominant wall direction modulo 90 degrees

Walls `j ∈ s` have normal azimuths `φ j` and weights `w j`. Their fourfold sum is
`z = ∑ w j exp (4 i φ j)` and the dominant direction is `dir = arg z / 4`, defined modulo
`π / 2`.

What is proven.

* (a) Equivariance. Rotating every wall by `δ` multiplies `z` by `exp (4 i δ)`, so the unit
  vector `z / ‖z‖` turns by `4 δ`, and when `z ≠ 0` the new `dir` equals the old `dir + δ`
  up to a whole multiple of `π / 2`.
* (b) Exactness. If every `φ j = ψ + k j π / 2` with integers `k j`, then
  `z = (∑ w j) exp (4 i ψ)` for any mix of the four orientations, and when `∑ w j > 0`,
  `dir = ψ` up to a whole multiple of `π / 2`.
* (c) Robustness. If `s` is nonempty, every `w j > 0`, and every `φ j` lies within `ε` of
  some `ψ + k j π / 2` with `ε < π / 8`, then `z ≠ 0` and `dir` lies within `ε` of
  `ψ + m π / 2` for some integer `m`.

Modelling assumptions. Azimuths are real numbers in radians and weights are real. `arg` is
Mathlib's principal argument in `(−π, π]`, so every statement about `dir` holds modulo
`π / 2`, which is the period of a Manhattan direction.
-/

open Complex Finset Real

namespace Drift.Manhattan

variable {ι : Type*}

/-- The fourfold wall sum `∑ w j exp (4 i φ j)`. -/
noncomputable def wallSum (s : Finset ι) (w φ : ι → ℝ) : ℂ :=
  ∑ j ∈ s, (w j : ℂ) * exp (↑(4 * φ j) * I)

/-- The dominant wall direction, meaningful modulo `π / 2`. -/
noncomputable def dir (s : Finset ι) (w φ : ι → ℝ) : ℝ := arg (wallSum s w φ) / 4

/-- Multiplying by `exp (θ i)` adds `θ` to the argument, modulo `2 π`. -/
lemma arg_exp_mul (θ : ℝ) {x : ℂ} (hx : x ≠ 0) :
    ∃ k : ℤ, arg (exp (θ * I) * x) = θ + arg x + 2 * π * k := by
  have h := arg_mul_coe_angle (exp_ne_zero (θ * I)) hx
  rw [← Real.Angle.coe_add, Real.Angle.angle_eq_iff_two_pi_dvd_sub, arg_exp_mul_I] at h
  obtain ⟨k, hk⟩ := h
  have hm := toIocMod_sub_self_eq_mul Real.two_pi_pos (-π) θ
  refine ⟨k - toIocDiv Real.two_pi_pos (-π) θ, ?_⟩
  push_cast
  linear_combination hk + hm

/-- Walls at `ψ + k j π / 2 + η j`: the sum factors as `exp (4 i ψ)` times the residual sum. -/
theorem wallSum_shift (s : Finset ι) (w : ι → ℝ) (ψ : ℝ) (k : ι → ℤ) (η : ι → ℝ) :
    wallSum s w (fun j => ψ + k j * (π / 2) + η j) = exp (↑(4 * ψ) * I) * wallSum s w η := by
  simp only [wallSum, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [show (↑(4 * (ψ + k j * (π / 2) + η j)) : ℂ) * I
      = ↑(4 * ψ) * I + (k j : ℂ) * (2 * π * I) + ↑(4 * η j) * I by push_cast; ring,
    Complex.exp_add, Complex.exp_add, exp_int_mul_two_pi_mul_I]
  ring

/-! ### (a) Equivariance -/

theorem wallSum_rotate (s : Finset ι) (w φ : ι → ℝ) (δ : ℝ) :
    wallSum s w (fun j => φ j + δ) = exp (↑(4 * δ) * I) * wallSum s w φ := by
  have h := wallSum_shift s w δ 0 φ
  simp only [Pi.zero_apply, Int.cast_zero, zero_mul, add_zero] at h
  simpa only [add_comm] using h

/-- The unit vector `z / ‖z‖` turns by `4 δ`. -/
theorem unit_rotate (s : Finset ι) (w φ : ι → ℝ) (δ : ℝ) :
    wallSum s w (fun j => φ j + δ) / (‖wallSum s w (fun j => φ j + δ)‖ : ℂ)
      = exp (↑(4 * δ) * I) * (wallSum s w φ / (‖wallSum s w φ‖ : ℂ)) := by
  rw [wallSum_rotate, norm_mul, norm_exp_ofReal_mul_I, one_mul, mul_div_assoc]

theorem dir_rotate (s : Finset ι) (w φ : ι → ℝ) (δ : ℝ) (h : wallSum s w φ ≠ 0) :
    ∃ k : ℤ, dir s w (fun j => φ j + δ) = dir s w φ + δ + k * (π / 2) := by
  obtain ⟨k, hk⟩ := arg_exp_mul (4 * δ) h
  refine ⟨k, ?_⟩
  rw [dir, dir, wallSum_rotate, hk]
  ring

/-! ### (b) Exactness -/

theorem wallSum_exact (s : Finset ι) (w φ : ι → ℝ) (ψ : ℝ) (k : ι → ℤ)
    (hφ : ∀ j ∈ s, φ j = ψ + k j * (π / 2)) :
    wallSum s w φ = ((∑ j ∈ s, w j : ℝ) : ℂ) * exp (↑(4 * ψ) * I) := by
  have hs : wallSum s w φ = wallSum s w (fun j => ψ + k j * (π / 2) + 0) :=
    sum_congr rfl fun j hj => by simp only [hφ j hj, add_zero]
  rw [hs, wallSum_shift s w ψ k (fun _ => 0), mul_comm]
  simp [wallSum, ofReal_sum]

theorem dir_exact (s : Finset ι) (w φ : ι → ℝ) (ψ : ℝ) (k : ι → ℤ)
    (hφ : ∀ j ∈ s, φ j = ψ + k j * (π / 2)) (hW : 0 < ∑ j ∈ s, w j) :
    ∃ m : ℤ, dir s w φ = ψ + m * (π / 2) := by
  obtain ⟨m, hm⟩ := arg_exp_mul (4 * ψ) (ofReal_ne_zero.mpr hW.ne')
  refine ⟨m, ?_⟩
  rw [dir, wallSum_exact s w φ ψ k hφ, mul_comm, hm, arg_ofReal_of_nonneg hW.le]
  ring

/-! ### (c) Robustness -/

/-- A term at angle `θ` with `|θ| ≤ c ≤ π` lies in the cone `|im| cos c ≤ sin c re`. -/
lemma cone_term (θ c : ℝ) (hθ : |θ| ≤ c) (hc : c ≤ π) :
    |Real.sin θ| * Real.cos c ≤ Real.sin c * Real.cos θ := by
  have habs : |Real.sin θ| = Real.sin |θ| := by
    rcases le_total 0 θ with h | h
    · rw [abs_of_nonneg h, abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi h (by
        linarith [le_abs_self θ]))]
    · rw [abs_of_nonpos h, Real.sin_neg, abs_of_nonpos]
      exact Real.sin_nonpos_of_nonpos_of_neg_pi_le h (by linarith [neg_abs_le θ])
  have hs := Real.sin_nonpos_of_nonpos_of_neg_pi_le (x := |θ| - c) (by linarith)
    (by linarith [abs_nonneg θ])
  rw [Real.sin_sub] at hs
  rw [habs, ← Real.cos_abs θ]
  linarith

/-- Residual angles within `c / 4` with `c < π / 2`: the sum lies in a cone of half-angle `c`. -/
lemma residual_arg (s : Finset ι) (w η : ι → ℝ) (c : ℝ) (hs : s.Nonempty)
    (hw : ∀ j ∈ s, 0 < w j) (hη : ∀ j ∈ s, |4 * η j| ≤ c) (hc : c < π / 2) :
    0 < (wallSum s w η).re ∧ |arg (wallSum s w η)| ≤ c := by
  set T := wallSum s w η
  have hre : T.re = ∑ j ∈ s, w j * Real.cos (4 * η j) := by
    simp only [T, wallSum, re_sum, re_ofReal_mul, exp_ofReal_mul_I_re]
  have him : T.im = ∑ j ∈ s, w j * Real.sin (4 * η j) := by
    simp only [T, wallSum, im_sum, im_ofReal_mul, exp_ofReal_mul_I_im]
  obtain ⟨j₀, hj₀⟩ := hs
  have hc0 : 0 ≤ c := (abs_nonneg _).trans (hη j₀ hj₀)
  have hpos : 0 < T.re := by
    rw [hre]
    refine sum_pos (fun j hj => mul_pos (hw j hj) (Real.cos_pos_of_mem_Ioo ⟨?_, ?_⟩)) ⟨j₀, hj₀⟩
    · linarith [neg_abs_le (4 * η j), hη j hj]
    · linarith [le_abs_self (4 * η j), hη j hj]
  refine ⟨hpos, ?_⟩
  -- Cone condition: `|im T| cos c ≤ sin c re T`.
  have hcone : |T.im| * Real.cos c ≤ Real.sin c * T.re := by
    rw [him, hre, mul_sum]
    calc |∑ j ∈ s, w j * Real.sin (4 * η j)| * Real.cos c
        ≤ (∑ j ∈ s, |w j * Real.sin (4 * η j)|) * Real.cos c :=
          mul_le_mul_of_nonneg_right (abs_sum_le_sum_abs _ _)
            (Real.cos_nonneg_of_mem_Icc ⟨by linarith, by linarith⟩)
      _ ≤ ∑ j ∈ s, Real.sin c * (w j * Real.cos (4 * η j)) := by
          rw [sum_mul]
          refine sum_le_sum fun j hj => ?_
          rw [abs_mul, abs_of_pos (hw j hj)]
          have := cone_term (4 * η j) c (hη j hj) (by linarith [Real.pi_pos])
          nlinarith [mul_le_mul_of_nonneg_left this (hw j hj).le]
  -- Hence `|im T| ≤ sin c ‖T‖`.
  have hsin0 : 0 ≤ Real.sin c := Real.sin_nonneg_of_nonneg_of_le_pi hc0 (by linarith)
  have hcos0 : 0 < Real.cos c := Real.cos_pos_of_mem_Ioo ⟨by linarith, hc⟩
  have hN : ‖T‖ ^ 2 = T.re ^ 2 + T.im ^ 2 := by
    rw [Complex.sq_norm, normSq_apply]; ring
  have hpy := Real.sin_sq_add_cos_sq c
  have him_le : |T.im| ≤ Real.sin c * ‖T‖ := by
    by_contra hlt
    push Not at hlt
    have h1 : (Real.sin c * ‖T‖) ^ 2 < |T.im| ^ 2 :=
      pow_lt_pow_left₀ hlt (mul_nonneg hsin0 (norm_nonneg _)) two_ne_zero
    have h2 : (|T.im| * Real.cos c) ^ 2 ≤ (Real.sin c * T.re) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) hcos0.le) hcone 2
    rw [mul_pow, hN, sq_abs] at h1
    rw [mul_pow, mul_pow, sq_abs] at h2
    nlinarith [sq_nonneg T.im, sq_nonneg T.re, sq_nonneg (Real.sin c)]
  -- `arg T = arcsin (im T / ‖T‖)` and arcsin is monotone.
  have hT : 0 < ‖T‖ := norm_pos_iff.mpr fun h => by simp [h] at hpos
  have hq : |T.im / ‖T‖| ≤ Real.sin c := by
    rw [abs_div, abs_of_pos hT, div_le_iff₀ hT]; exact him_le
  have hcs : Real.arcsin (Real.sin c) = c := Real.arcsin_sin (by linarith) (by linarith)
  rw [arg_of_re_nonneg hpos.le, abs_le]
  constructor
  · have := Real.arcsin_le_arcsin (neg_le_of_abs_le hq)
    rwa [Real.arcsin_neg, hcs] at this
  · have := Real.arcsin_le_arcsin (le_of_abs_le hq)
    rwa [hcs] at this

theorem dir_robust (s : Finset ι) (w φ : ι → ℝ) (ψ ε : ℝ) (k : ι → ℤ) (hs : s.Nonempty)
    (hw : ∀ j ∈ s, 0 < w j) (hε : ε < π / 8)
    (hφ : ∀ j ∈ s, |φ j - (ψ + k j * (π / 2))| ≤ ε) :
    wallSum s w φ ≠ 0 ∧ ∃ m : ℤ, |dir s w φ - (ψ + m * (π / 2))| ≤ ε := by
  set η : ι → ℝ := fun j => φ j - (ψ + k j * (π / 2))
  have hsplit : wallSum s w φ = exp (↑(4 * ψ) * I) * wallSum s w η := by
    have hφη : (fun j => ψ + k j * (π / 2) + η j) = φ := funext fun j => by simp only [η]; ring
    rw [← wallSum_shift, hφη]
  have hη : ∀ j ∈ s, |4 * η j| ≤ 4 * ε := fun j hj => by
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
    linarith [hφ j hj]
  obtain ⟨hre, harg⟩ := residual_arg s w η (4 * ε) hs hw hη (by linarith)
  have hT : wallSum s w η ≠ 0 := fun h => by simp [h] at hre
  refine ⟨hsplit ▸ mul_ne_zero (exp_ne_zero _) hT, ?_⟩
  obtain ⟨m, hm⟩ := arg_exp_mul (4 * ψ) hT
  refine ⟨m, ?_⟩
  rw [dir, hsplit, hm]
  rw [show (4 * ψ + arg (wallSum s w η) + 2 * π * m) / 4 - (ψ + m * (π / 2))
      = arg (wallSum s w η) / 4 by ring, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
  linarith

end Drift.Manhattan
