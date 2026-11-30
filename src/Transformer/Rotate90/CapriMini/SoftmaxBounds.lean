module

public import Transformer.Rotate90.CapriMini.ExpFastBounds
public import Batteries.Data.Vector.Lemmas

/-!
# Softmax bounds using the same numerator in the denominator

The capri-mini softmax in `experiments/rotate90_analytic/lean/CapriMiniNumerical/Model.lean`
divides each exponential by a sum containing that exponential. An interval
for one probability uses the same endpoint for its numerator and its term
in the denominator. The interval for the sum of the other terms is supplied
separately.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

variable {bits : ℕ}

/-- Enclose `x / (x + y)` for a positive exponential `x`
and the nonnegative sum `y` of the competing exponentials. -/
def probabilityBounds (exponent competitors : DyadicBounds bits) : DyadicBounds bits :=
  if 0 ≤ exponent.lo ∧ 0 ≤ competitors.lo ∧
      0 < exponent.lo + competitors.hi ∧ 0 < exponent.hi + competitors.lo then
    ⟨(DyadicBounds.rational exponent.lo (exponent.lo + competitors.hi) bits).lo,
      (DyadicBounds.rational exponent.hi (exponent.hi + competitors.lo) bits).hi⟩
  else ⟨0, DyadicBounds.scaleAt bits⟩

/-- The range guarantee for the coupled softmax fraction. A supplied
exponential enclosure can be calculated by any sound method. -/
theorem probabilityBounds_sound {exponent competitors : DyadicBounds bits} {x y : ℝ}
    (hx : exponent.Holds x) (hy : competitors.Holds y) (hx0 : 0 < x) (hy0 : 0 ≤ y) :
    (probabilityBounds exponent competitors).Holds (x / (x + y)) := by
  have hs := DyadicBounds.scaleAt_pos bits
  have hp : 0 < x + y := add_pos_of_pos_of_nonneg hx0 hy0
  unfold probabilityBounds
  by_cases h : 0 ≤ exponent.lo ∧ 0 ≤ competitors.lo ∧
      0 < exponent.lo + competitors.hi ∧ 0 < exponent.hi + competitors.lo
  · rw [ite_eq_left h]
    have hc : (0 : ℝ) ≤ (competitors.lo : ℝ) := by exact_mod_cast h.2.1
    have hl : (0 : ℝ) < (exponent.lo : ℝ) + competitors.hi := by exact_mod_cast h.2.2.1
    have hu : (0 : ℝ) < (exponent.hi : ℝ) + competitors.lo := by exact_mod_cast h.2.2.2
    have lower : (exponent.lo : ℝ) / ((exponent.lo : ℝ) + competitors.hi) ≤ x / (x + y) := by
      rw [div_le_div_iff₀ hl hp]
      have h₁ := mul_le_mul_of_nonneg_right hx.1 hy0
      have h₂ := mul_le_mul_of_nonneg_left hy.2 hx0.le
      exact (by nlinarith only [h₁, h₂])
    have upper : x / (x + y) ≤ (exponent.hi : ℝ) / ((exponent.hi : ℝ) + competitors.lo) := by
      rw [div_le_div_iff₀ hp hu]
      have h₁ := mul_le_mul_of_nonneg_left hy.1 hx0.le
      have h₂ := mul_le_mul_of_nonneg_right hx.2 hy0
      exact (by nlinarith only [h₁, h₂])
    have lo := DyadicBounds.rational_sound exponent.lo (exponent.lo + competitors.hi)
      (by exact_mod_cast hl) bits
    have hi := DyadicBounds.rational_sound exponent.hi (exponent.hi + competitors.lo)
      (by exact_mod_cast hu) bits
    exact ⟨lo.1.trans (by
        push_cast
        exact mul_le_mul_of_nonneg_left lower hs.le),
      (by
        push_cast at hi
        exact (mul_le_mul_of_nonneg_left upper hs.le).trans hi.2)⟩
  · simp only [ite_eq_right h, DyadicBounds.Holds, Int.cast_zero]
    constructor
    · exact mul_nonneg hs.le (div_nonneg hx0.le hp.le)
    · simpa only [mul_one] using mul_le_mul_of_nonneg_left
        ((div_le_iff₀ hp).2 (by linarith : x ≤ 1 * (x + y))) hs.le

example : (probabilityBounds (.exact 1) (.exact 3)).Holds (1 / 4 : ℝ) := by
  have h := probabilityBounds_sound (DyadicBounds.exact_sound 1) (DyadicBounds.exact_sound 3)
    (by norm_num) (by norm_num)
  norm_num at h
  exact h

/-- Compute all the probabilities from one materialized vector of
exponential enclosures. Removing a term from each endpoint sum gives
the two sums of competitors without a second rounding pass. -/
def probabilitiesFromExp {n : ℕ} (e : Vector (DyadicBounds bits) n) :
    Vector (DyadicBounds bits) n :=
  let total := DyadicBounds.sum e.get
  Vector.ofFn fun i =>
    probabilityBounds (e.get i) ⟨total.lo - (e.get i).lo, total.hi - (e.get i).hi⟩

theorem probabilitiesFromExp_sound {n : ℕ} {e : Vector (DyadicBounds bits) n}
    {z : Fin n → ℝ} (he : ∀ j, (e.get j).Holds (Real.exp (z j))) (i : Fin n) :
    ((probabilitiesFromExp e).get i).Holds
      (Real.exp (z i) / ∑ j, Real.exp (z j)) := by
  let rest := Finset.univ.erase i
  have hsum := Finset.sum_erase_add Finset.univ (fun j => Real.exp (z j)) (Finset.mem_univ i)
  have hp : 0 ≤ ∑ j ∈ rest, Real.exp (z j) :=
    Finset.sum_nonneg fun j _ => (Real.exp_pos (z j)).le
  have hRest := DyadicBounds.sumOn_sound (s := rest) fun j _ => he j
  have hEnds : DyadicBounds.sumOn rest e.get =
      ⟨(DyadicBounds.sum e.get).lo - (e.get i).lo,
        (DyadicBounds.sum e.get).hi - (e.get i).hi⟩ := by
    unfold DyadicBounds.sum DyadicBounds.sumOn rest
    congr 1
    · exact eq_sub_of_add_eq (Finset.sum_erase_add _ _ (Finset.mem_univ i))
    · exact eq_sub_of_add_eq (Finset.sum_erase_add _ _ (Finset.mem_univ i))
  rw [hEnds] at hRest
  rw [probabilitiesFromExp, Vector.get_ofFn]
  have h := probabilityBounds_sound (he i) hRest (Real.exp_pos _) hp
  rwa [add_comm (Real.exp (z i)), hsum] at h

def collectExponentialRow {n : ℕ} (evaluate : Fin n → Option (DyadicBounds bits)) :
    Option (Vector (DyadicBounds bits) n) :=
  let bounds := Vector.ofFn evaluate
  if (List.finRange n).all fun i => (bounds.get i).isSome then
    some (bounds.map fun v => v.getD (.exact 0 bits))
  else none

/-- Check the entries separately before assembling the exponential row. -/
theorem collectExponentialRow_eq_some_iff {n : ℕ} {E : Vector (DyadicBounds bits) n}
    {evaluate : Fin n → Option (DyadicBounds bits)} :
    collectExponentialRow evaluate = some E ↔ ∀ i, evaluate i = some (E.get i) := by
  unfold collectExponentialRow
  constructor
  · intro h i
    dsimp only at h
    split at h
    · rename_i hAll
      have hi := List.all_eq_true.1 hAll i (List.mem_finRange i)
      rw [← Option.some.inj h, Vector.get_map, Vector.get_ofFn]
      cases hEntry : evaluate i with
      | none => simp [Vector.get_ofFn, hEntry] at hi
      | some b => rfl
    · cases h
  · intro h
    have hAll : ((List.finRange n).all fun i => ((Vector.ofFn evaluate).get i).isSome) = true := by
      apply List.all_eq_true.mpr
      intro i _
      simp only [Vector.get_ofFn, h, Option.isSome_some]
    rw [ite_eq_left hAll]
    apply congrArg some
    apply Vector.ext
    intro j hj
    change ((Vector.ofFn evaluate).map (fun v => v.getD (.exact 0 bits))).get ⟨j, hj⟩ = _
    rw [Vector.get_map, Vector.get_ofFn, h]
    rfl

example {n : ℕ} (E : Vector (DyadicBounds bits) n) : collectExponentialRow (some ∘ E.get) = some E :=
  collectExponentialRow_eq_some_iff.2 (fun _ => rfl)

/-- Materialize the exponential enclosures with enough range reduction for each logit. -/
def exponentialRowBounds {n : ℕ} (X : Vector (DyadicBounds bits) n) (terms halvings : ℕ) :
    Option (Vector (DyadicBounds bits) n) :=
  collectExponentialRow fun i => (X.get i).expReplayBounds terms halvings

theorem exponentialRowBounds_sound {n : ℕ} {X E : Vector (DyadicBounds bits) n}
    {z : Fin n → ℝ} {terms halvings : ℕ} (hx : ∀ i, (X.get i).Holds (z i))
    (h : exponentialRowBounds X terms halvings = some E) :
    ∀ i, (E.get i).Holds (Real.exp (z i)) :=
  fun i => DyadicBounds.expReplayBounds_sound (hx i) (collectExponentialRow_eq_some_iff.1 h i)

/-- Reuse the reference row's exponentials where its logits are close enough
to the actual logits. Other entries can still use the ordinary evaluator. -/
def exponentialRowAround {n : ℕ} (X X₀ E₀ : Vector (DyadicBounds bits) n) (terms halvings : ℕ) :
    Option (Vector (DyadicBounds bits) n) :=
  collectExponentialRow fun i => (X.get i).expAroundBounds (X₀.get i) (E₀.get i) terms halvings

theorem exponentialRowAround_sound {n : ℕ} {X X₀ E₀ E : Vector (DyadicBounds bits) n}
    {z z₀ : Fin n → ℝ} {terms halvings : ℕ} (hx : ∀ i, (X.get i).Holds (z i))
    (hx₀ : ∀ i, (X₀.get i).Holds (z₀ i)) (he₀ : ∀ i, (E₀.get i).Holds (Real.exp (z₀ i)))
    (h : exponentialRowAround X X₀ E₀ terms halvings = some E) :
    ∀ i, (E.get i).Holds (Real.exp (z i)) :=
  fun i => DyadicBounds.expAroundBounds_sound (hx i) (hx₀ i) (he₀ i) (collectExponentialRow_eq_some_iff.1 h i)

/-- The complete interval softmax on a finite row. -/
def softmaxBounds {n : ℕ} (X : Vector (DyadicBounds bits) n) (terms halvings : ℕ) :
    Option (Vector (DyadicBounds bits) n) :=
  (exponentialRowBounds X terms halvings).map probabilitiesFromExp

/-- Successful evaluation bounds each probability in the exact full-vocabulary softmax. -/
theorem softmaxBounds_sound {n : ℕ} {X P : Vector (DyadicBounds bits) n}
    {z : Fin n → ℝ} {terms halvings : ℕ} (hx : ∀ i, (X.get i).Holds (z i))
    (h : softmaxBounds X terms halvings = some P) :
    ∀ i, (P.get i).Holds (Real.exp (z i) / ∑ j, Real.exp (z j)) := by
  cases hE : exponentialRowBounds X terms halvings with
  | none => simp [softmaxBounds, hE] at h
  | some E =>
    simp only [softmaxBounds, hE, Option.map_some, Option.some.injEq] at h
    subst P
    exact probabilitiesFromExp_sound (exponentialRowBounds_sound hx hE)

/-- Shift the entire logit row before applying the exponential bounds. -/
theorem softmaxBounds_shift_sound {n : ℕ} {X P : Vector (DyadicBounds bits) n}
    {z : Fin n → ℝ} {shift : ℝ} {terms halvings : ℕ}
    (hx : ∀ i, (X.get i).Holds (z i - shift))
    (h : softmaxBounds X terms halvings = some P) (i : Fin n) :
    (P.get i).Holds (Real.exp (z i) / ∑ j, Real.exp (z j)) := by
  have hp := softmaxBounds_sound hx h i
  rwa [Real.exp_sub, show (∑ j, Real.exp (z j - shift)) =
    (∑ j, Real.exp (z j)) / Real.exp shift by simp only [Real.exp_sub, Finset.sum_div],
    div_div_div_cancel_right₀ (Real.exp_ne_zero shift)] at hp

example : (softmaxBounds (Vector.ofFn fun _ : Fin 2 => DyadicBounds.exact 0 128) 32 0).isSome =
    true := by decide

set_option maxRecDepth 4096 in
example :
    let logits := Vector.ofFn fun i : Fin 2 => DyadicBounds.exact (if i = 0 then 0 else -350) 96
    ((softmaxBounds logits 30 5).map fun row => decide ((row.get 1).hi ≤ 2)).getD false = true := by
  decide +kernel

end Transformer.Rotate90.CapriMini
