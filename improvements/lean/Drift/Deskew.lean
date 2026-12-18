import Mathlib

/-!
# Sweep skew: the seam jump equals the per-sweep motion

What is proven. A sensor moves by `t` per sweep at constant velocity. A static world point
`p` captured at sweep fraction `s` is seen at `p − s t` in the frame of the `s = 0` instant.
The same point captured at `s = 1/2` and at `s = −1/2` appears `‖t‖` apart: the seam jump
equals the step. Adding `s t` back to each point removes the skew exactly.

Modelling assumptions. Constant translational velocity over the sweep and no rotation, in
any real normed vector space.
-/

namespace Drift.Deskew

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Where a static point `p` appears when captured at sweep fraction `s`. -/
def seen (p t : V) (s : ℝ) : V := p - s • t

/-- Undo the skew of a point captured at sweep fraction `s`. -/
def deskew (q t : V) (s : ℝ) : V := q + s • t

theorem seam_jump (p t : V) : seen p t (1 / 2) - seen p t (-1 / 2) = -t := by
  simp only [seen]
  rw [sub_sub_sub_cancel_left, ← sub_smul]
  norm_num

theorem norm_seam_jump (p t : V) : ‖seen p t (1 / 2) - seen p t (-1 / 2)‖ = ‖t‖ := by
  rw [seam_jump, norm_neg]

theorem deskew_seen (p t : V) (s : ℝ) : deskew (seen p t s) t s = p := by
  simp [deskew, seen]

/-- After deskewing, both sides of the seam land on the same point. -/
theorem deskew_seam (p t : V) :
    deskew (seen p t (1 / 2)) t (1 / 2) = deskew (seen p t (-1 / 2)) t (-1 / 2) := by
  rw [deskew_seen, deskew_seen]

end Drift.Deskew
