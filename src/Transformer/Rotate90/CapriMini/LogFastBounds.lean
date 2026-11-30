module

public import Transformer.Rotate90.CapriMini.ExpFastBounds
public import Transformer.Rotate90.CapriMini.LogBounds

/-!
# Range reduction for high-precision Box–Muller logarithms

Taking square roots brings the positive argument close to one. Use
a narrower Taylor tail on a finer dyadic grid before multiplying the
logarithm by the number of powers removed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits : ℕ}

def logReducedBounds (X : DyadicBounds bits) (terms order : ℕ) : DyadicBounds bits :=
  let truncated := (logSeries X terms).2.neg
  truncated.widen (rational 2 ((2 : ℤ) ^ (order * (terms + 1))) bits)

theorem logReducedBounds_sound {X : DyadicBounds bits} {x : ℝ} {terms order : ℕ}
    (hx : X.Holds x) (hOrder : 0 < order) (hRadius : |x| ≤ 1 / (2 : ℝ)^order) :
    (logReducedBounds X terms order).Holds (Real.log (1 - x)) := by
  let tail := (2 : ℝ) ^ (order * (terms + 1))
  let polynomial := ∑ j ∈ Finset.range terms, x ^ (j + 1) / ((j : ℝ) + 1)
  have htruncated := neg_sound (logSeries_sound hx terms).2
  have hhalf : 1 / (2 : ℝ)^order ≤ 1 / 2 := by
    apply div_le_div_of_nonneg_left (by norm_num) (by norm_num)
    exact (pow_one (2 : ℝ)).symm.le.trans
      (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) hOrder)
  have hsmall := hRadius.trans hhalf
  have hdenom : (1 / 2 : ℝ) ≤ 1 - |x| := by linarith
  have hError : |Real.log (1 - x) - (-polynomial)| ≤ 2 / tail := by
    rw [sub_neg_eq_add, add_comm]
    calc
      _ ≤ |x| ^ (terms + 1) / (1 - |x|) :=
        Real.abs_log_sub_add_sum_range_le (hsmall.trans_lt (by norm_num)) terms
      _ ≤ |x| ^ (terms + 1) / (1 / 2) :=
        div_le_div_of_nonneg_left (pow_nonneg (abs_nonneg _) _) (by norm_num) hdenom
      _ ≤ (1 / (2 : ℝ)^order) ^ (terms + 1) / (1 / 2) :=
        div_le_div_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) hRadius _) (by norm_num)
      _ = _ := by rw [div_pow, one_pow, ← pow_mul]; dsimp only [tail]; ring
  exact widen_sound htruncated
    (by simpa only [Int.cast_ofNat, Int.cast_pow] using
      rational_sound 2 ((2 : ℤ) ^ (order * (terms + 1))) (by positivity) bits) hError

def logRootSequence : ℕ → DyadicBounds bits → DyadicBounds bits
  | 0, X => X
  | n + 1, X => logRootSequence n X.sqrt

theorem logRootSequence_sound {X : DyadicBounds bits} {x : ℝ}
    (hx : X.Holds x) (hn : 0 ≤ x) (roots : ℕ) :
    ∃ y, (logRootSequence roots X).Holds y ∧ Real.log x = (2 : ℝ)^roots * Real.log y := by
  induction roots generalizing X x with
  | zero => exact ⟨x, hx, by rw [pow_zero, one_mul]⟩
  | succ n ih =>
    obtain ⟨y, hY, hLog⟩ := ih (sqrt_sound hx hn) (Real.sqrt_nonneg x)
    refine ⟨y, hY, ?_⟩
    rw [Real.log_sqrt hn] at hLog
    rw [pow_succ]
    linarith only [hLog]

/-- Check the small-argument radius on the working grid after taking roots. -/
def logWithRoots (X : DyadicBounds bits) (roots terms : ℕ) : Option (DyadicBounds bits) :=
  let guard := roots + 16
  let u := (exact 1 (bits + guard)).add (logRootSequence roots (X.padPrecision guard)).neg
  let radius := scaleAt (bits + guard - roots)
  if 0 < roots ∧ -radius ≤ u.lo ∧ u.hi ≤ radius then
    let L := logReducedBounds u terms roots
    some (((exact ((2 : ℕ)^roots) (bits + guard)).mul L).trimPrecision (bits := bits))
  else none

theorem logWithRoots_sound {X Y : DyadicBounds bits} {x : ℝ} {roots terms : ℕ}
    (hx : X.Holds x) (hn : 0 ≤ x) (h : logWithRoots X roots terms = some Y) :
    Y.Holds (Real.log x) := by
  let guard := roots + 16
  let root := logRootSequence roots (X.padPrecision guard)
  let u := (exact 1 (bits + guard)).add root.neg
  let radius := scaleAt (bits + guard - roots)
  change (if 0 < roots ∧ -radius ≤ u.lo ∧ u.hi ≤ radius then some _ else none) = some Y at h
  split at h
  · rename_i hRange
    obtain rfl := Option.some.inj h
    obtain ⟨y, hy, hLog⟩ := logRootSequence_sound (padPrecision_sound hx guard) hn roots
    have hu : u.Holds (1 - y) := by
      rw [sub_eq_add_neg]
      exact add_sound (by simpa only [Int.cast_one] using exact_sound 1 (bits + guard)) (neg_sound hy)
    have hRadius : (radius : ℝ) = (scaleAt (bits + guard) : ℝ) * (1 / (2 : ℝ)^roots) := by
      have hScale : scaleAt (bits + guard) = radius * (2 : ℤ)^roots := by
        show scaleAt (bits + guard) = scaleAt (bits + guard - roots) * (2 : ℤ)^roots
        rw [scaleAt, scaleAt, ← pow_add, Nat.sub_add_cancel (by dsimp only [guard]; omega)]
      rw [hScale, Int.cast_mul, Int.cast_pow, Int.cast_ofNat]
      field_simp
    have hlo : -(radius : ℝ) ≤ (u.lo : ℝ) := by exact_mod_cast hRange.2.1
    have hhi : (u.hi : ℝ) ≤ radius := by exact_mod_cast hRange.2.2
    have hSmall : |1 - y| ≤ 1 / (2 : ℝ)^roots := by
      apply abs_le.2
      constructor
      · apply le_of_mul_le_mul_left _ (scaleAt_pos (bits + guard))
        rw [mul_neg, ← hRadius]
        exact hlo.trans hu.1
      · apply le_of_mul_le_mul_left _ (scaleAt_pos (bits + guard))
        rw [← hRadius]
        exact hu.2.trans hhi
    have hReduced := logReducedBounds_sound (terms := terms) hu hRange.1 hSmall
    rw [sub_sub_cancel] at hReduced
    have hFactor : (exact ((2 : ℕ)^roots) (bits + guard)).Holds ((2 : ℝ)^roots) := by
      simpa only [Int.cast_natCast, Int.cast_pow, Int.cast_ofNat, Nat.cast_pow, Nat.cast_ofNat] using
        exact_sound ((2 : ℕ)^roots) (bits + guard)
    rw [hLog]
    exact trimPrecision_sound (mul_sound hFactor hReduced)
  · cases h

def logHighPrecisionBounds (X : DyadicBounds bits) (doublings : ℕ) : Option (DyadicBounds bits) :=
  let roots := bits.sqrt / 2 + 1
  let terms := bits / roots + 2
  let scaled := (exact ((2 : ℕ)^doublings) bits).mul X
  (logWithRoots scaled roots terms).bind fun L =>
    if doublings = 0 then some L else
      (logWithRoots (rational 1 2 bits) roots terms).map fun H =>
        L.add ((exact doublings bits).mul H)

theorem logHighPrecisionBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {doublings : ℕ}
    (hx : X.Holds x) (hpos : 0 < x) (h : logHighPrecisionBounds X doublings = some Y) :
    Y.Holds (Real.log x) := by
  let roots := bits.sqrt / 2 + 1
  let terms := bits / roots + 2
  let scaled := (exact ((2 : ℕ)^doublings) bits).mul X
  let r := (2 : ℝ)^doublings * x
  change (logWithRoots scaled roots terms).bind _ = some Y at h
  cases hL : logWithRoots scaled roots terms with
  | none => rw [hL, Option.bind_none] at h; cases h
  | some L =>
    rw [hL, Option.bind_some] at h
    have hr : scaled.Holds r := by
      simpa only [Int.cast_natCast, Int.cast_pow, Int.cast_ofNat, Nat.cast_pow, Nat.cast_ofNat, r, scaled] using
        mul_sound (exact_sound ((2 : ℕ)^doublings) bits) hx
    have hLog := logWithRoots_sound hr (by dsimp only [r]; positivity) hL
    by_cases hd : doublings = 0
    · rw [ite_eq_left hd, Option.some.injEq] at h
      subst Y
      simpa only [r, hd, pow_zero, one_mul] using hLog
    · rw [ite_eq_right hd] at h
      cases hH : logWithRoots (rational 1 2 bits) roots terms with
      | none => rw [hH, Option.map_none] at h; cases h
      | some H =>
        rw [hH, Option.map_some, Option.some.injEq] at h
        subst Y
        have hh : (rational 1 2 bits).Holds (1 / 2 : ℝ) := by
          simpa only [Int.cast_one, Int.cast_ofNat] using rational_sound 1 2 (by decide) bits
        have hHalf := logWithRoots_sound hh (by norm_num) hH
        have hPower : Real.log r + (doublings : ℝ) * Real.log (1 / 2) = Real.log x := by
          rw [one_div, Real.log_inv]
          dsimp only [r]
          rw [Real.log_mul (by positivity) hpos.ne', Real.log_pow]
          ring
        rw [← hPower]
        exact add_sound hLog (mul_sound
          (by simpa only [Int.cast_natCast] using exact_sound doublings bits) hHalf)

/-- Use the range-reduced logarithm on high-precision grids, with the
original range check available whenever the tighter test fails. -/
def logReplayBounds (X : DyadicBounds bits) (terms doublings : ℕ) : Option (DyadicBounds bits) :=
  if 1024 ≤ bits then
    match logHighPrecisionBounds X doublings with
    | some result => some result
    | none => logBounds X terms doublings
  else logBounds X terms doublings

theorem logReplayBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {terms doublings : ℕ}
    (hx : X.Holds x) (hpos : 0 < x) (h : logReplayBounds X terms doublings = some Y) :
    Y.Holds (Real.log x) := by
  unfold logReplayBounds at h
  split at h
  · cases hFast : logHighPrecisionBounds X doublings with
    | none => rw [hFast] at h; exact logBounds_sound hx hpos h
    | some result =>
      rw [hFast, Option.some.injEq] at h
      subst Y
      exact logHighPrecisionBounds_sound hx hpos hFast
  · exact logBounds_sound hx hpos h

theorem logReplayBounds_isSome {X : DyadicBounds bits} {terms doublings : ℕ}
    (h : (logBounds X terms doublings).isSome = true) :
    (logReplayBounds X terms doublings).isSome = true := by
  unfold logReplayBounds
  split
  · cases logHighPrecisionBounds X doublings <;> first | exact h | rfl
  · exact h

set_option maxRecDepth 4096 in
example : ((rational 1 8 128).logHighPrecisionBounds 2).any
    (fun bound => decide (bound.hi - bound.lo ≤ 16)) = true := by decide +kernel

end Transformer.Rotate90.CapriMini.DyadicBounds
