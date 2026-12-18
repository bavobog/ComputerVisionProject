import Mathlib

/-!
# Frame offset: a fixed frame rotation costs translation error, not rotation error

What is proven.

* (a) In the plane (complex numbers), rotating a vector `t` by an angle `δ` moves it by
  exactly `2 |sin (δ/2)| ‖t‖`.
* (b) In 3D, for the rotation `Q` about the z axis by `δ` and `t = (x, y, z)`,
  `‖Q⁻¹ t − t‖² = 4 sin²(δ/2) (x² + y²)`. Only the horizontal part of `t` counts.
* (c) Take a rigid motion `Δ = (R, t)` (true segment motion) and an estimate expressed in a
  frame rotated by a fixed orthogonal `Q`, i.e. `Q Δ Q⁻¹`. The KITTI-style segment error
  `(Q Δ Q⁻¹)⁻¹ Δ` has translation `Q Rᵀ (Q⁻¹ t − t)`, whose length is `‖Q⁻¹ t − t‖`, and
  rotation `Q Rᵀ Q⁻¹ R`, which is the identity whenever `R` commutes with `Q`.

Together: a fixed yaw offset of the frame by `δ` costs every segment exactly
`2 |sin(δ/2)|` times its horizontal length in translation error, and no rotation error
when the segment's rotation is a yaw (commutes with `Q`).

Modelling assumptions. Rigid motions are pairs `(R, t)` with `R` orthogonal (`Rᵀ R = 1`),
composition `(R₁, t₁)(R₂, t₂) = (R₁ R₂, R₁ t₂ + t₁)` and inverse `(Rᵀ, −Rᵀ t)`. The squared
Euclidean norm of a vector `v : Fin 3 → ℝ` is written `v ⬝ᵥ v`. `Q` is any orthogonal matrix
in (c); (b) gives the value for the yaw rotation.
-/

open Complex Matrix

namespace Drift.Conjugation

/-- Squared-chord identity: `(cos δ − 1)² + sin² δ = 4 sin²(δ/2)`. -/
lemma chord_sq (δ : ℝ) :
    (Real.cos δ - 1) ^ 2 + Real.sin δ ^ 2 = 4 * Real.sin (δ / 2) ^ 2 := by
  have h2 : δ = 2 * (δ / 2) := by ring
  rw [h2, Real.cos_two_mul, Real.sin_two_mul]
  have := Real.sin_sq_add_cos_sq (δ / 2)
  simp only [show 2 * (δ / 2) / 2 = δ / 2 by ring]
  nlinarith [this]

/-- `‖exp(δ I) − 1‖ = 2 |sin(δ/2)|`. -/
lemma norm_exp_sub_one (δ : ℝ) :
    ‖Complex.exp (δ * I) - 1‖ = 2 * |Real.sin (δ / 2)| := by
  have hsq : ‖Complex.exp (δ * I) - 1‖ ^ 2 = (2 * |Real.sin (δ / 2)|) ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im,
      Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im, mul_pow, sq_abs]
    nlinarith [chord_sq δ]
  have h1 : 0 ≤ ‖Complex.exp (δ * I) - 1‖ := norm_nonneg _
  have h2 : 0 ≤ 2 * |Real.sin (δ / 2)| := by positivity
  exact (pow_left_inj₀ h1 h2 two_ne_zero).mp hsq

/-- (a) Rotating a planar vector by `δ` moves it by exactly `2 |sin(δ/2)| ‖t‖`. -/
theorem norm_rotate_sub (δ : ℝ) (t : ℂ) :
    ‖Complex.exp (δ * I) * t - t‖ = 2 * |Real.sin (δ / 2)| * ‖t‖ := by
  rw [show Complex.exp (δ * I) * t - t = (Complex.exp (δ * I) - 1) * t by ring,
    norm_mul, norm_exp_sub_one]

/-- (a), as stated with the inverse rotation `exp(−δ I)`. -/
theorem norm_rotate_inv_sub (δ : ℝ) (t : ℂ) :
    ‖Complex.exp (-(δ : ℂ) * I) * t - t‖ = 2 * |Real.sin (δ / 2)| * ‖t‖ := by
  have := norm_rotate_sub (-δ) t
  rw [show ((-δ : ℝ) : ℂ) = -(δ : ℂ) by push_cast; ring] at this
  rw [this, show -δ / 2 = -(δ / 2) by ring, Real.sin_neg, abs_neg]

/-- Rotation about the z axis by `δ`. -/
noncomputable def rotZ (δ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![Real.cos δ, -Real.sin δ, 0; Real.sin δ, Real.cos δ, 0; 0, 0, 1]

lemma rotZ_transpose_mul (δ : ℝ) : (rotZ δ)ᵀ * rotZ δ = 1 := by
  have := Real.sin_sq_add_cos_sq δ
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotZ, Matrix.mul_apply, Fin.sum_univ_three] <;> nlinarith [this]

lemma rotZ_inv (δ : ℝ) : (rotZ δ)⁻¹ = (rotZ δ)ᵀ :=
  Matrix.inv_eq_left_inv (rotZ_transpose_mul δ)

/-- (b) `‖Q⁻¹ t − t‖² = 4 sin²(δ/2) (x² + y²)` for the yaw rotation `Q = rotZ δ`. -/
theorem rotZ_inv_sub_sq (δ : ℝ) (t : Fin 3 → ℝ) :
    ((rotZ δ)⁻¹ *ᵥ t - t) ⬝ᵥ ((rotZ δ)⁻¹ *ᵥ t - t)
      = 4 * Real.sin (δ / 2) ^ 2 * (t 0 ^ 2 + t 1 ^ 2) := by
  rw [rotZ_inv, ← chord_sq]
  simp [rotZ, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  ring

/-- A rigid motion `x ↦ R x + t`. -/
structure Rigid (n : Type*) [Fintype n] [DecidableEq n] where
  R : Matrix n n ℝ
  t : n → ℝ

namespace Rigid

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `(R₁, t₁)(R₂, t₂) = (R₁ R₂, R₁ t₂ + t₁)`. -/
def comp (a b : Rigid n) : Rigid n := ⟨a.R * b.R, a.R *ᵥ b.t + a.t⟩

/-- `(R, t)⁻¹ = (Rᵀ, −Rᵀ t)` (valid for orthogonal `R`). -/
def inv (a : Rigid n) : Rigid n := ⟨a.Rᵀ, -(a.Rᵀ *ᵥ a.t)⟩

/-- The pure rotation `(Q, 0)`. -/
def rot (Q : Matrix n n ℝ) : Rigid n := ⟨Q, 0⟩

/-- The estimate seen through a fixed frame rotation `Q`: `Q Δ Q⁻¹`. -/
def conj (Q : Matrix n n ℝ) (Δ : Rigid n) : Rigid n := comp (comp (rot Q) Δ) (inv (rot Q))

/-- The KITTI segment error of an estimate against the truth `Δ`: `est⁻¹ Δ`. -/
def segErr (est Δ : Rigid n) : Rigid n := comp (inv est) Δ

end Rigid

open Rigid

variable {n : Type*} [Fintype n] [DecidableEq n]

lemma mul_transpose_eq_one {Q : Matrix n n ℝ} (hQ : Qᵀ * Q = 1) : Q * Qᵀ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq n n ℝ rfl).mp hQ

/-- (c) The segment error of the conjugated estimate `Q Δ Q⁻¹` against `Δ = (R, t)`. Its
rotation is `Q Rᵀ Qᵀ R` (`Qᵀ = Q⁻¹`) and its translation is `Q Rᵀ (Qᵀ t − t)`. -/
theorem segErr_conj (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (Δ : Rigid n) :
    segErr (conj Q Δ) Δ = ⟨Q * Δ.Rᵀ * Qᵀ * Δ.R, (Q * Δ.Rᵀ) *ᵥ (Qᵀ *ᵥ Δ.t - Δ.t)⟩ := by
  simp only [segErr, conj, Rigid.comp, Rigid.inv, rot, Matrix.mulVec_zero, neg_zero, add_zero,
    zero_add, Matrix.transpose_mul, Matrix.transpose_transpose]
  congr 1
  · simp only [Matrix.mul_assoc]
  · rw [Matrix.mulVec_sub, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec,
      show Q * (Δ.Rᵀ * Qᵀ) * Q = Q * Δ.Rᵀ * (Qᵀ * Q) by simp only [Matrix.mul_assoc], hQ,
      Matrix.mul_one, show Q * (Δ.Rᵀ * Qᵀ) = Q * Δ.Rᵀ * Qᵀ by simp only [Matrix.mul_assoc]]
    abel

/-- An orthogonal map preserves the squared norm `v ⬝ᵥ v`. -/
lemma dot_self_mulVec {A : Matrix n n ℝ} (hA : Aᵀ * A = 1) (v : n → ℝ) :
    (A *ᵥ v) ⬝ᵥ (A *ᵥ v) = v ⬝ᵥ v := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, hA,
    Matrix.vecMul_one]

/-- (c) The error translation has the length of `Q⁻¹ t − t`. -/
theorem segErr_conj_t_sq (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (Δ : Rigid n)
    (hR : Δ.Rᵀ * Δ.R = 1) :
    (segErr (conj Q Δ) Δ).t ⬝ᵥ (segErr (conj Q Δ) Δ).t
      = (Qᵀ *ᵥ Δ.t - Δ.t) ⬝ᵥ (Qᵀ *ᵥ Δ.t - Δ.t) := by
  rw [segErr_conj Q hQ Δ]
  apply dot_self_mulVec
  rw [Matrix.transpose_mul, Matrix.transpose_transpose,
    show Δ.R * Qᵀ * (Q * Δ.Rᵀ) = Δ.R * (Qᵀ * Q) * Δ.Rᵀ by simp only [Matrix.mul_assoc], hQ,
    Matrix.mul_one, (Matrix.mul_eq_one_comm_of_card_eq n n ℝ rfl).mp hR]

/-- (c) If the segment rotation commutes with `Q`, the error has no rotation. -/
theorem segErr_conj_R_eq_one (Q : Matrix n n ℝ) (hQ : Qᵀ * Q = 1) (Δ : Rigid n)
    (hR : Δ.Rᵀ * Δ.R = 1) (hcomm : Δ.R * Q = Q * Δ.R) :
    (segErr (conj Q Δ) Δ).R = 1 := by
  rw [segErr_conj Q hQ Δ]
  have hc : Δ.Rᵀ * Qᵀ = Qᵀ * Δ.Rᵀ := by
    rw [← Matrix.transpose_mul, ← Matrix.transpose_mul, hcomm]
  show Q * Δ.Rᵀ * Qᵀ * Δ.R = 1
  rw [Matrix.mul_assoc Q, hc, ← Matrix.mul_assoc, mul_transpose_eq_one hQ, Matrix.one_mul, hR]

/-- Yaw offset, all together: if the estimate is the truth seen in a frame rotated by `δ`
about z, the segment error's squared translation is `4 sin²(δ/2) (x² + y²)` and, for a yaw
segment rotation, its rotation is the identity. -/
theorem yaw_offset_segment_error (δ : ℝ) (Δ : Rigid (Fin 3)) (hR : Δ.Rᵀ * Δ.R = 1) :
    (segErr (conj (rotZ δ) Δ) Δ).t ⬝ᵥ (segErr (conj (rotZ δ) Δ) Δ).t
      = 4 * Real.sin (δ / 2) ^ 2 * (Δ.t 0 ^ 2 + Δ.t 1 ^ 2) := by
  rw [segErr_conj_t_sq _ (rotZ_transpose_mul δ) Δ hR, ← rotZ_inv, rotZ_inv_sub_sq]

end Drift.Conjugation
