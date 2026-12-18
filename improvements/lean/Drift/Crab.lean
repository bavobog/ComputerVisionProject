import Drift.Conjugation

/-!
# Body-frame crab equals a frame rotation (planar)

What is proven.

* A planar odometry run is a list of steps `(θᵢ, tᵢ)`: turn `θᵢ`, translate `tᵢ` in the body
  frame. Headings are `Θₙ = Σ_{i<n} θᵢ`, positions `pₙ = Σ_{i<n} exp(Θᵢ I) tᵢ`. If every
  body-frame translation is rotated by the same crab angle `δ` (`tᵢ' = exp(δ I) tᵢ`) and the
  turns are unchanged, then every position is rotated by `δ`: `pₙ' = exp(δ I) pₙ`, and the
  headings are unchanged.
* Corollary (with `Drift.Conjugation`): for every segment `a → b`, the KITTI-style segment
  error `est⁻¹ ∘ true` has zero heading and translation length exactly
  `2 |sin(δ/2)| ‖p_b − p_a‖` (the chord of the segment).
* Self-calibration: if the true steps have no crab (`tᵢ = ℓᵢ` real, `ℓᵢ > 0`) and the
  estimate is `tᵢ' = exp(δ I) ℓᵢ` with `δ ∈ (−π, π]`, then the estimate's own crab
  `arg tᵢ'` is `δ` for every step, and de-rotating each step by `exp(−arg tᵢ' I)` recovers
  the true positions exactly.

Modelling assumptions. Planar rigid motions are pairs `(θ, t) : ℝ × ℂ` with composition
`(θ₁, t₁)(θ₂, t₂) = (θ₁ + θ₂, exp(θ₁ I) t₂ + t₁)` and inverse `(−θ, −exp(−θ I) t)`. Steps are
indexed by `ℕ`; only the first `n` matter for `pₙ`. The range `(−π, π]` is the range of
`Complex.arg`.
-/

open Complex

namespace Drift.Crab

/-- Heading after `n` steps. -/
def heading (θ : ℕ → ℝ) (n : ℕ) : ℝ := ∑ i ∈ Finset.range n, θ i

/-- Position after `n` steps. -/
noncomputable def pos (θ : ℕ → ℝ) (t : ℕ → ℂ) (n : ℕ) : ℂ :=
  ∑ i ∈ Finset.range n, Complex.exp (heading θ i * I) * t i

/-- Rotating every body-frame step by `δ` rotates every position by `δ`. -/
theorem pos_crab (θ : ℕ → ℝ) (t : ℕ → ℂ) (δ : ℝ) (n : ℕ) :
    pos θ (fun i => Complex.exp (δ * I) * t i) n = Complex.exp (δ * I) * pos θ t n := by
  simp only [pos, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring


/-- Planar rigid motion `(θ, t)`. -/
abbrev Pose := ℝ × ℂ

/-- `(θ₁, t₁)(θ₂, t₂) = (θ₁ + θ₂, exp(θ₁ I) t₂ + t₁)`. -/
noncomputable def comp (a b : Pose) : Pose := (a.1 + b.1, Complex.exp (a.1 * I) * b.2 + a.2)

/-- `(θ, t)⁻¹ = (−θ, −exp(−θ I) t)`. -/
noncomputable def inv (a : Pose) : Pose := (-a.1, -(Complex.exp (-(a.1 : ℂ) * I) * a.2))

/-- Pose after `n` steps. -/
noncomputable def pose (θ : ℕ → ℝ) (t : ℕ → ℂ) (n : ℕ) : Pose := (heading θ n, pos θ t n)

/-- The crabbed run's pose: same heading, position rotated by `δ`. -/
theorem pose_crab (θ : ℕ → ℝ) (t : ℕ → ℂ) (δ : ℝ) (n : ℕ) :
    pose θ (fun i => Complex.exp (δ * I) * t i) n
      = (heading θ n, Complex.exp (δ * I) * pos θ t n) := by
  simp only [pose, pos_crab]

/-- Relative motion of the segment `a → b`. -/
noncomputable def rel (θ : ℕ → ℝ) (t : ℕ → ℂ) (a b : ℕ) : Pose :=
  comp (inv (pose θ t a)) (pose θ t b)

/-- KITTI segment error `est⁻¹ ∘ true`. -/
noncomputable def segErr (est tru : Pose) : Pose := comp (inv est) tru

lemma exp_neg_mul_exp (x : ℝ) : Complex.exp (-(x : ℂ) * I) * Complex.exp (x * I) = 1 := by
  rw [← Complex.exp_add]; ring_nf; exact Complex.exp_zero

/-- Corollary: zero heading error on every segment. -/
theorem segErr_heading (θ : ℕ → ℝ) (t : ℕ → ℂ) (δ : ℝ) (a b : ℕ) :
    (segErr (rel θ (fun i => Complex.exp (δ * I) * t i) a b) (rel θ t a b)).1 = 0 := by
  simp only [segErr, rel, comp, inv, pose]
  ring

/-- Corollary: the translation error of every segment is `2 |sin(δ/2)|` times its chord. -/
theorem segErr_translation (θ : ℕ → ℝ) (t : ℕ → ℂ) (δ : ℝ) (a b : ℕ) :
    ‖(segErr (rel θ (fun i => Complex.exp (δ * I) * t i) a b) (rel θ t a b)).2‖
      = 2 * |Real.sin (δ / 2)| * ‖pos θ t b - pos θ t a‖ := by
  simp only [segErr, rel, comp, inv, pose, pos_crab]
  set A := heading θ a
  set B := heading θ b
  set s := pos θ t b - pos θ t a
  set E := Complex.exp (δ * I)
  -- the error translation is `−exp(−(B−A) I) exp(−A I) (E s − s)`
  have h1 : ∀ x : ℝ, ‖Complex.exp (x * I)‖ = 1 := Complex.norm_exp_ofReal_mul_I
  calc _ = ‖-(Complex.exp (↑(-(-A + B)) * I) * Complex.exp (↑(-A) * I)) * (E * s - s)‖ := by
        congr 1; simp only [s]; push_cast; ring
    _ = ‖E * s - s‖ := by rw [norm_mul, norm_neg, norm_mul, h1, h1, one_mul, one_mul]
  exact Drift.Conjugation.norm_rotate_sub δ s

/-- Self-calibration: the estimate's own crab is `δ` on every step. -/
theorem arg_crab_step (ℓ : ℝ) (hℓ : 0 < ℓ) (δ : ℝ) (hδ : δ ∈ Set.Ioc (-Real.pi) Real.pi) :
    Complex.arg (Complex.exp (δ * I) * ℓ) = δ := by
  rw [mul_comm, Complex.arg_ofReal_mul hℓ, Complex.exp_mul_I]
  exact Complex.arg_cos_add_sin_mul_I hδ

/-- Self-calibration: de-rotating each estimated step by its own crab recovers the true
positions exactly. -/
theorem derotate_recovers (θ : ℕ → ℝ) (ℓ : ℕ → ℝ) (hℓ : ∀ i, 0 < ℓ i) (δ : ℝ)
    (hδ : δ ∈ Set.Ioc (-Real.pi) Real.pi) (n : ℕ) :
    let t' : ℕ → ℂ := fun i => Complex.exp (δ * I) * ℓ i
    pos θ (fun i => Complex.exp (-(Complex.arg (t' i) : ℂ) * I) * t' i) n
      = pos θ (fun i => (ℓ i : ℂ)) n := by
  intro t'
  have : ∀ i, Complex.exp (-(Complex.arg (t' i) : ℂ) * I) * t' i = ℓ i := by
    intro i
    simp only [t', arg_crab_step (ℓ i) (hℓ i) δ hδ, ← mul_assoc, exp_neg_mul_exp, one_mul]
  simp only [this]

end Drift.Crab
