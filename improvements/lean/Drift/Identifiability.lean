import Mathlib

/-!
# Identifiability: per-ring elevation versus sensor height

What is proven. A ring `k` of the lidar sees the flat ground at range `ρ k`. A height error
`h` and an elevation error `ε` on that ring shift the measured ground height by
`−h + ε ρ k` (small angles).

* (a) With a separate elevation error per ring, the parameters are not identifiable from the
  ground heights when every `ρ k ≠ 0`: `(h, ε)` and `(h + t, ε + t/ρ)` give the same
  heights. Concretely `(0, 0)` and `(1, k ↦ 1/ρ k)` collide.
* (b) With one common elevation offset `d` for all rings, `(h, d) ↦ (k ↦ −h + d ρ k)` is
  injective if and only if at least two rings have different ranges.

Modelling assumptions. Linearized ground-height model; exact (noise-free) heights; `K` rings
indexed by `Fin K`.
-/

namespace Drift.Identifiability

variable {K : ℕ}

/-- Per-ring model. -/
def perRing (ρ : Fin K → ℝ) (p : ℝ × (Fin K → ℝ)) : Fin K → ℝ := fun k => -p.1 + p.2 k * ρ k

/-- Common-offset model. -/
def common (ρ : Fin K → ℝ) (p : ℝ × ℝ) : Fin K → ℝ := fun k => -p.1 + p.2 * ρ k

/-- (a) The shift `(h, ε) ↦ (h + t, ε + t/ρ)` leaves the heights unchanged. -/
theorem perRing_shift (ρ : Fin K → ℝ) (hρ : ∀ k, ρ k ≠ 0) (h t : ℝ) (ε : Fin K → ℝ) :
    perRing ρ (h + t, fun k => ε k + t / ρ k) = perRing ρ (h, ε) := by
  funext k
  simp only [perRing]
  field_simp [hρ k]
  ring

/-- (a) The per-ring model is not injective. -/
theorem perRing_not_injective (ρ : Fin K → ℝ) (hρ : ∀ k, ρ k ≠ 0) :
    ¬ Function.Injective (perRing ρ) := by
  intro hinj
  have := hinj (perRing_shift ρ hρ 0 1 0)
  simp at this

/-- (b) The common-offset model is injective iff two rings have different ranges. -/
theorem common_injective_iff (ρ : Fin K → ℝ) :
    Function.Injective (common ρ) ↔ ∃ k l, ρ k ≠ ρ l := by
  constructor
  · intro hinj
    by_contra hall
    push Not at hall
    cases K with
    | zero =>
      have := hinj (a₁ := (0, 0)) (a₂ := (0, 1)) (funext fun k => k.elim0)
      simp at this
    | succ K =>
      have heq : common ρ (0, 0) = common ρ (ρ 0, 1) := by
        funext k; simp only [common, hall k 0]; ring
      have := hinj heq
      simp at this
  · rintro ⟨k, l, hkl⟩ ⟨h, d⟩ ⟨h', d'⟩ heq
    have hk := congr_fun heq k
    have hl := congr_fun heq l
    simp only [common] at hk hl
    have hd : (d - d') * (ρ k - ρ l) = 0 := by linarith
    have hd' : d = d' := by
      rcases mul_eq_zero.mp hd with h0 | h0
      · linarith
      · exact absurd (sub_eq_zero.mp h0) hkl
    subst hd'
    have : h = h' := by linarith
    rw [this]

end Drift.Identifiability
