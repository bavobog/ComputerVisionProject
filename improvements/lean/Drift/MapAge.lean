import Mathlib

/-!
# Drift rate = matcher bias / mean age of the map

What is proven. Model the pose error `e k` after scan `k` (along one axis). Each scan is
matched against a map built from earlier scans; the map content of age `j + 1` (scan
`k − (j+1)`) carries weight `w j`, the weights sum to 1, and the matcher adds a constant bias
`β`:

  `e k = Σ_j w j · e (k − (j+1)) + β`   for every `k ≥ m`.

A steadily drifting error `e k = r k + c` (any offset `c`) satisfies this recursion for all
`k ≥ m` if and only if `r · ā = β`, where `ā = Σ_j w j (j+1)` is the mean age of the map.
When the weights are nonnegative, `ā ≥ 1 > 0`, so the drift rate is `r = β / ā`: halving the
bias or doubling the map's mean age halves the drift.

Modelling assumptions. Scalar error, constant bias, fixed weights over a finite window of
`m` past scans, linear (plus offset) error growth. Stability (that every solution approaches
this line) is not proven here.
-/

namespace Drift.MapAge

variable {m : ℕ}

/-- Mean age of the map. -/
def meanAge (w : Fin m → ℝ) : ℝ := ∑ j, w j * ((j : ℝ) + 1)

/-- The map-age recursion holds at scan `k`. -/
def Recurs (w : Fin m → ℝ) (β : ℝ) (e : ℕ → ℝ) (k : ℕ) : Prop :=
  e k = ∑ j : Fin m, w j * e (k - (j + 1)) + β

lemma recurs_linear_iff (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (β r c : ℝ) (k : ℕ) (hk : m ≤ k) :
    Recurs w β (fun k => r * k + c) k ↔ r * meanAge w = β := by
  have hsum : ∑ j : Fin m, w j * (r * ((k - (j + 1) : ℕ) : ℝ) + c)
      = r * k + c - r * meanAge w := by
    have : ∀ j : Fin m, w j * (r * ((k - (j + 1) : ℕ) : ℝ) + c)
        = (r * k + c) * w j - r * (w j * ((j : ℝ) + 1)) := by
      intro j
      have hj : (j : ℕ) + 1 ≤ k := by omega
      rw [Nat.cast_sub hj]; push_cast; ring
    rw [Finset.sum_congr rfl fun j _ => this j, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.mul_sum, hw, meanAge]
    ring
  simp only [Recurs, hsum]
  constructor <;> intro h <;> linarith

/-- The line `e k = r k + c` solves the recursion at every `k ≥ m` iff `r · ā = β`. -/
theorem linear_solution_iff (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (β r c : ℝ) :
    (∀ k, m ≤ k → Recurs w β (fun k => r * k + c) k) ↔ r * meanAge w = β :=
  ⟨fun h => (recurs_linear_iff w hw β r c m le_rfl).mp (h m le_rfl),
   fun h k hk => (recurs_linear_iff w hw β r c k hk).mpr h⟩

/-- With nonnegative weights summing to 1 the mean age is at least 1. -/
theorem one_le_meanAge (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (hpos : ∀ j, 0 ≤ w j) :
    1 ≤ meanAge w := by
  rw [← hw, meanAge]
  exact Finset.sum_le_sum fun j _ => by
    have : (0 : ℝ) ≤ j := Nat.cast_nonneg _
    nlinarith [hpos j]

/-- Drift rate = bias / mean age. -/
theorem drift_rate (w : Fin m → ℝ) (hw : ∑ j, w j = 1) (hpos : ∀ j, 0 ≤ w j) (β r c : ℝ) :
    (∀ k, m ≤ k → Recurs w β (fun k => r * k + c) k) ↔ r = β / meanAge w := by
  have ha : meanAge w ≠ 0 := by linarith [one_le_meanAge w hw hpos]
  rw [linear_solution_iff w hw, eq_div_iff ha]

end Drift.MapAge
