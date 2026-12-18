import Mathlib

/-!
# The vertical from walls is not biased by a common elevation error

What is proven. Let `g` be the true vertical (unit) and `uⱼ` the horizontal normals of `N`
walls (`uⱼ ⬝ g = 0`) whose directions balance (`Σⱼ uⱼ = 0`). A common beam-elevation error
`d` tilts every measured normal the same way: `nⱼ = cos d • uⱼ + sin d • g`. The scatter
matrix of the measured normals is `M v = Σⱼ (nⱼ ⬝ v) • nⱼ`. Then

* `M g = (N sin² d) • g`: the vertical is still an eigenvector, and
* for every horizontal `v` (`v ⬝ g = 0`), `(M v) ⬝ g = 0`: the scatter does not mix the
  vertical with the horizontal plane.

So the vertical estimated as an eigenvector of the wall scatter is exactly `g`; a common
elevation error changes its eigenvalue, not its direction. (Whether `g` is the least
eigenvalue depends on the wall layout and is not claimed here.)

Modelling assumptions. Vectors are `Fin 3 → ℝ` with the dot product; `g ⬝ g = 1`; the walls'
normals are horizontal and sum to zero; the elevation error is the same for every wall.
Unit length of `uⱼ` is not needed.
-/

namespace Drift.Gravity

open Finset

variable {ι : Type*} [Fintype ι]

/-- Measured (tilted) wall normal. -/
noncomputable def tilt (d : ℝ) (g : Fin 3 → ℝ) (u : Fin 3 → ℝ) : Fin 3 → ℝ :=
  Real.cos d • u + Real.sin d • g

/-- Scatter matrix of the measured normals, as a map. -/
noncomputable def scatter (n : ι → Fin 3 → ℝ) (v : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ∑ j, (n j ⬝ᵥ v) • n j

variable (d : ℝ) (g : Fin 3 → ℝ) (u : ι → Fin 3 → ℝ)

omit [Fintype ι] in
lemma tilt_dot_g (hg : g ⬝ᵥ g = 1) (hu : ∀ j, u j ⬝ᵥ g = 0) (j : ι) :
    tilt d g (u j) ⬝ᵥ g = Real.sin d := by
  simp [tilt, add_dotProduct, smul_dotProduct, hu j, hg]

/-- `g` is an eigenvector of the scatter, with eigenvalue `N sin² d`. -/
theorem scatter_g (hg : g ⬝ᵥ g = 1) (hu : ∀ j, u j ⬝ᵥ g = 0) (hsum : ∑ j, u j = 0) :
    scatter (fun j => tilt d g (u j)) g = ((Fintype.card ι : ℝ) * Real.sin d ^ 2) • g := by
  have h : ∀ j, (tilt d g (u j) ⬝ᵥ g) • tilt d g (u j)
      = (Real.sin d * Real.cos d) • u j + (Real.sin d ^ 2) • g := by
    intro j
    rw [tilt_dot_g d g u hg hu, tilt, smul_add, smul_smul, smul_smul, sq]
  simp only [scatter, h, sum_add_distrib, ← smul_sum, hsum, smul_zero, zero_add, sum_const,
    card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, mul_comm]

/-- No mixing: the scatter maps horizontal vectors to horizontal vectors. -/
theorem scatter_horizontal (hg : g ⬝ᵥ g = 1) (hu : ∀ j, u j ⬝ᵥ g = 0) (hsum : ∑ j, u j = 0)
    (v : Fin 3 → ℝ) (hv : v ⬝ᵥ g = 0) :
    scatter (fun j => tilt d g (u j)) v ⬝ᵥ g = 0 := by
  simp only [scatter, sum_dotProduct, smul_dotProduct, tilt_dot_g d g u hg hu, smul_eq_mul]
  have : ∑ j, tilt d g (u j) ⬝ᵥ v = 0 := by
    simp only [tilt, add_dotProduct, smul_dotProduct, smul_eq_mul, sum_add_distrib, ← mul_sum,
      ← sum_dotProduct, hsum, zero_dotProduct, dotProduct_comm g v, hv, mul_zero, sum_const_zero]
    ring
  rw [← sum_mul, this, zero_mul]

end Drift.Gravity
