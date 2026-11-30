module

public import Mathlib.Algebra.Order.Ring.Int
public import Mathlib.Tactic.Ring

/-!
# Exact integer products of interval endpoints

For ordered intervals with a fixed sign on either operand, evaluate
only the two products that give the extrema. Unordered endpoints use
the minimum and maximum of all four corner products.
For narrow high-precision intervals one full product can also be
reused to obtain the other from the small endpoint differences.
-/

@[expose] public section


namespace Transformer.Rotate90.CapriMini

def fourProductEndpoints (a b c d : ℤ) : ℤ × ℤ :=
  let ac := a * c
  let ad := a * d
  let bc := b * c
  let bd := b * d
  (min (min ac ad) (min bc bd), max (max ac ad) (max bc bd))

/-- Compute two selected corners. When enabled and both differences are
small, reconstruct the second corner by expanding the endpoint shift. -/
@[inline] def cornerProducts (share : Bool) (x y x' y' : ℤ) : ℤ × ℤ :=
  let p := x * y
  if share then
    let dx := x' - x
    let dy := y' - y
    if max dx.natAbs.log2 dy.natAbs.log2 + 64 < min x'.natAbs.log2 y'.natAbs.log2 then
      (p, p + x * dy + dx * y')
    else (p, x' * y')
  else (p, x' * y')

private theorem cornerProducts_eq (share : Bool) (x y x' y' : ℤ) :
    cornerProducts share x y x' y' = (x * y, x' * y') := by
  cases share
  · rfl
  · unfold cornerProducts
    simp only [↓reduceIte]
    split
    · congr 1
      ring
    · rfl

def signedProductEndpointsUsing (share : Bool) (a b c d : ℤ) : ℤ × ℤ :=
  if a ≤ b ∧ c ≤ d then
    if 0 ≤ a then
      cornerProducts share (if 0 ≤ c then a else b) c (if 0 ≤ d then b else a) d
    else if b ≤ 0 then
      cornerProducts share (if 0 ≤ d then a else b) d (if 0 ≤ c then b else a) c
    else if 0 ≤ c then cornerProducts share a d b d
    else if d ≤ 0 then cornerProducts share b c a c
    else (min (a * d) (b * c), max (a * c) (b * d))
  else fourProductEndpoints a b c d

def signedProductEndpoints (a b c d : ℤ) : ℤ × ℤ :=
  signedProductEndpointsUsing false a b c d

private theorem fourProducts_comm (a b c d : ℤ) :
    fourProductEndpoints a b c d = fourProductEndpoints c d a b := by
  unfold fourProductEndpoints
  rw [mul_comm a c, mul_comm a d, mul_comm b c, mul_comm b d]
  apply Prod.ext <;> dsimp only <;> ac_rfl

private theorem fourProducts_nonneg {a b c d : ℤ} (ha : 0 ≤ a) (hab : a ≤ b) (hcd : c ≤ d) :
    fourProductEndpoints a b c d =
      ((if 0 ≤ c then a else b) * c, (if 0 ≤ d then b else a) * d) := by
  have ha' := mul_le_mul_of_nonneg_left hcd ha
  have hb' := mul_le_mul_of_nonneg_left hcd (ha.trans hab)
  apply Prod.ext
  · simp only [fourProductEndpoints, min_eq_left ha', min_eq_left hb']
    split
    · rename_i hc
      exact min_eq_left (mul_le_mul_of_nonneg_right hab hc)
    · rename_i hc
      exact min_eq_right (mul_le_mul_of_nonpos_right hab (le_of_not_ge hc))
  · simp only [fourProductEndpoints, max_eq_right ha', max_eq_right hb']
    split
    · rename_i hd
      exact max_eq_right (mul_le_mul_of_nonneg_right hab hd)
    · rename_i hd
      exact max_eq_left (mul_le_mul_of_nonpos_right hab (le_of_not_ge hd))

private theorem fourProducts_nonpos {a b c d : ℤ} (hb : b ≤ 0) (hab : a ≤ b) (hcd : c ≤ d) :
    fourProductEndpoints a b c d =
      ((if 0 ≤ d then a else b) * d, (if 0 ≤ c then b else a) * c) := by
  have ha' := mul_le_mul_of_nonpos_left hcd (hab.trans hb)
  have hb' := mul_le_mul_of_nonpos_left hcd hb
  apply Prod.ext
  · simp only [fourProductEndpoints, min_eq_right ha', min_eq_right hb']
    split
    · rename_i hd
      exact min_eq_left (mul_le_mul_of_nonneg_right hab hd)
    · rename_i hd
      exact min_eq_right (mul_le_mul_of_nonpos_right hab (le_of_not_ge hd))
  · simp only [fourProductEndpoints, max_eq_left ha', max_eq_left hb']
    split
    · rename_i hc
      exact max_eq_right (mul_le_mul_of_nonneg_right hab hc)
    · rename_i hc
      exact max_eq_left (mul_le_mul_of_nonpos_right hab (le_of_not_ge hc))

theorem signedProductEndpointsUsing_eq (share : Bool) (a b c d : ℤ) :
    signedProductEndpointsUsing share a b c d = fourProductEndpoints a b c d := by
  unfold signedProductEndpointsUsing
  simp only [cornerProducts_eq]
  split
  · rename_i h
    split
    · exact (fourProducts_nonneg ‹_› h.1 h.2).symm
    · rename_i ha
      split
      · exact (fourProducts_nonpos ‹_› h.1 h.2).symm
      · rename_i hb
        split
        · rename_i hc
          rw [fourProducts_comm, fourProducts_nonneg hc h.2 h.1,
            ite_eq_right ha, ite_eq_left (le_of_not_ge hb)]
          simp only [mul_comm]
        · rename_i hc
          split
          · rename_i hd
            rw [fourProducts_comm, fourProducts_nonpos hd h.2 h.1,
              ite_eq_right ha, ite_eq_left (le_of_not_ge hb)]
            simp only [mul_comm]
          · rename_i hd
            have hAC := mul_nonneg_of_nonpos_of_nonpos (le_of_not_ge ha) (le_of_not_ge hc)
            have hAD := mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge ha) (le_of_not_ge hd)
            have hBC := mul_nonpos_of_nonneg_of_nonpos (le_of_not_ge hb) (le_of_not_ge hc)
            have hBD := mul_nonneg (le_of_not_ge hb) (le_of_not_ge hd)
            simp only [fourProductEndpoints, min_eq_right (hAD.trans hAC), min_eq_left (hBC.trans hBD),
              max_eq_left (hAD.trans hAC), max_eq_right (hBC.trans hBD)]
  · rfl

theorem signedProductEndpoints_eq (a b c d : ℤ) :
    signedProductEndpoints a b c d = fourProductEndpoints a b c d :=
  signedProductEndpointsUsing_eq false a b c d

end Transformer.Rotate90.CapriMini
