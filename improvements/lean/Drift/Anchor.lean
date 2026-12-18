import Mathlib

/-!
# Yaw anchor: a weak heading prior keeps the heading error bounded

What is proven. Let the heading error follow `e (k+1) = (1 − α) (e k + β)`: each step the
matcher adds a bias `β`, then an anchor with gain `α` pulls the heading back toward the
stored wall direction (for example `α = w / (I + w)`, the prior's share in `Drift.Blend`).

* With `α ≠ 0`, the closed form is `e k = (1 − α)^k (e 0 − e∞) + e∞` with
  `e∞ = (1 − α) β / α`.
* With `0 < α ≤ 1`, `|e k| ≤ |e 0| + |β| (1 − α) / α` for every `k`, and `e k → e∞`.
* Without an anchor (`α = 0`), `e k = e 0 + k β`, which leaves every bound when `β ≠ 0`.

Modelling assumptions. Scalar heading error, a constant per-step bias, and a constant gain.
The anchor is assumed to fire every step and to point at the true direction.
-/

namespace Drift.Anchor

/-- Heading error after `k` steps. -/
def err (α β e₀ : ℝ) : ℕ → ℝ
  | 0 => e₀
  | k + 1 => (1 - α) * (err α β e₀ k + β)

/-- The fixed point of the recursion. -/
noncomputable def errInf (α β : ℝ) : ℝ := (1 - α) * β / α

theorem err_closed (α β e₀ : ℝ) (hα : α ≠ 0) (k : ℕ) :
    err α β e₀ k = (1 - α) ^ k * (e₀ - errInf α β) + errInf α β := by
  induction k with
  | zero => simp [err]
  | succ k ih =>
    rw [err, ih, pow_succ]
    unfold errInf
    field_simp
    ring

theorem err_bound (α β e₀ : ℝ) (h0 : 0 < α) (h1 : α ≤ 1) (k : ℕ) :
    |err α β e₀ k| ≤ |e₀| + |β| * (1 - α) / α := by
  have hc : 0 ≤ 1 - α := by linarith
  have hq : 0 ≤ |β| * (1 - α) / α := by positivity
  induction k with
  | zero => simp [err]; exact hq
  | succ k ih =>
    rw [err, abs_mul, abs_of_nonneg hc]
    have hs : |err α β e₀ k + β| ≤ |e₀| + |β| * (1 - α) / α + |β| :=
      (abs_add_le _ _).trans (by linarith)
    have key : (1 - α) * (|e₀| + |β| * (1 - α) / α + |β|)
        = (1 - α) * |e₀| + |β| * (1 - α) / α := by
      field_simp
      ring
    calc (1 - α) * |err α β e₀ k + β|
        ≤ (1 - α) * (|e₀| + |β| * (1 - α) / α + |β|) := mul_le_mul_of_nonneg_left hs hc
      _ = (1 - α) * |e₀| + |β| * (1 - α) / α := key
      _ ≤ |e₀| + |β| * (1 - α) / α := by nlinarith [abs_nonneg e₀]

theorem err_tendsto (α β e₀ : ℝ) (h0 : 0 < α) (h1 : α ≤ 1) :
    Filter.Tendsto (err α β e₀) Filter.atTop (nhds (errInf α β)) := by
  have hp : Filter.Tendsto (fun k : ℕ => (1 - α) ^ k) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have h := (hp.mul_const (e₀ - errInf α β)).add_const (errInf α β)
  simp only [zero_mul, zero_add] at h
  rwa [show err α β e₀ = fun k => (1 - α) ^ k * (e₀ - errInf α β) + errInf α β from
    funext (err_closed α β e₀ h0.ne')]

/-- No anchor: the bias accumulates linearly. -/
theorem err_no_anchor (β e₀ : ℝ) (k : ℕ) : err 0 β e₀ k = e₀ + k * β := by
  induction k with
  | zero => simp [err]
  | succ k ih => rw [err, ih]; push_cast; ring

/-- No anchor and a nonzero bias: the heading error exceeds every bound. -/
theorem err_no_anchor_unbounded (β e₀ : ℝ) (hβ : β ≠ 0) (M : ℝ) :
    ∃ k : ℕ, M < |err 0 β e₀ k| := by
  have hb : 0 < |β| := abs_pos.mpr hβ
  obtain ⟨k, hk⟩ := exists_nat_gt ((M + |e₀|) / |β|)
  refine ⟨k, ?_⟩
  rw [err_no_anchor, div_lt_iff₀ hb] at *
  have h1 : |(k : ℝ) * β| = k * |β| := by rw [abs_mul, Nat.abs_cast]
  have h2 : |(k : ℝ) * β| - |e₀| ≤ |e₀ + k * β| := by
    have := abs_sub_abs_le_abs_sub ((k : ℝ) * β) (-e₀)
    simpa [sub_neg_eq_add, add_comm] using this
  linarith

end Drift.Anchor
