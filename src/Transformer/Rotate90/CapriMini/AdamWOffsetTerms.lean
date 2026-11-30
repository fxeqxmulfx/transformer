module

public import Transformer.Rotate90.CapriMini.AdamWOffsetBounds
public import Transformer.Rotate90.CapriMini.DotProductBounds
public import Batteries.Data.Vector.Lemmas

/-!
# Shared error terms in scalar AdamW

Each term has one uncertain source shared across its three coefficients.
Apply the AdamW transition to the coefficients before projecting to intervals.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Matrix

variable {bits : ℕ}

abbrev AdamWTerm := (Fin 3 → ℝ) × ℝ
abbrev AdamWBoundTerm (bits : ℕ) := Vector (DyadicBounds bits) 3 × DyadicBounds bits

def AdamWBoundTerm.Encloses (B : AdamWBoundTerm bits) (t : AdamWTerm) : Prop :=
  (∀ i, (B.1.get i).Holds (t.1 i)) ∧ B.2.Holds t.2

noncomputable def adamwTermSum (ts : List AdamWTerm) : Fin 3 → ℝ :=
  (ts.map fun t => t.2 • t.1).sum

def adamwTermSumBounds (ts : List (AdamWBoundTerm bits)) : Vector (DyadicBounds bits) 3 :=
  .ofFn fun i => ts.foldr (fun t acc => (t.2.mul (t.1.get i)).add acc) (.exact 0 bits)

theorem adamwTermSumBounds_sound {bs : List (AdamWBoundTerm bits)} {ts : List AdamWTerm}
    (h : List.Forall₂ AdamWBoundTerm.Encloses bs ts) (i : Fin 3) :
    ((adamwTermSumBounds bs).get i).Holds (adamwTermSum ts i) := by
  induction h with
  | nil =>
    simpa only [adamwTermSumBounds, adamwTermSum, Vector.get_ofFn, List.foldr_nil,
      List.map_nil, List.sum_nil, Pi.zero_apply, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  | cons h₁ _ ih =>
    simp only [adamwTermSumBounds, adamwTermSum, Vector.get_ofFn, List.foldr_cons,
      List.map_cons, List.sum_cons, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at ih ⊢
    exact DyadicBounds.add_sound (DyadicBounds.mul_sound h₁.2 (h₁.1 i)) ih

theorem adamwTermSum_append (ts us : List AdamWTerm) :
    adamwTermSum (ts ++ us) = adamwTermSum ts + adamwTermSum us := by
  simp only [adamwTermSum, List.map_append, List.sum_append]

def transportAdamWTerm (T : Matrix (Fin 3) (Fin 3) (DyadicBounds bits))
    (t : AdamWBoundTerm bits) : AdamWBoundTerm bits :=
  (Vector.ofFn fun i => DyadicBounds.dotBounds (T i) t.1.get, t.2)

theorem transportAdamWTerms_sound
    {B : Matrix (Fin 3) (Fin 3) (DyadicBounds bits)} {T : Matrix (Fin 3) (Fin 3) ℝ}
    {bs : List (AdamWBoundTerm bits)} {ts : List AdamWTerm}
    (hB : ∀ i j, (B i j).Holds (T i j))
    (h : List.Forall₂ AdamWBoundTerm.Encloses bs ts) :
    List.Forall₂ AdamWBoundTerm.Encloses
      (bs.map (transportAdamWTerm B)) (ts.map fun t => (T.mulVec t.1, t.2)) := by
  induction h with
  | nil => exact .nil
  | cons h₁ _ ih =>
    refine .cons ⟨fun i => ?_, h₁.2⟩ ih
    simpa only [transportAdamWTerm, Vector.get_ofFn, Matrix.mulVec, dotProduct] using
      DyadicBounds.dotBounds_sound (hB i) h₁.1

theorem adamwTermSum_transport (T : Matrix (Fin 3) (Fin 3) ℝ) (ts : List AdamWTerm) :
    adamwTermSum (ts.map fun t => (T.mulVec t.1, t.2)) = T.mulVec (adamwTermSum ts) := by
  induction ts with
  | nil => simp [adamwTermSum]
  | cons t ts ih =>
    simp only [adamwTermSum, List.map_cons, List.sum_cons] at ih ⊢
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, ih]

/-- Represent each coordinate of a box as an independent source. -/
def adamwAxisTerms (B : Vector (DyadicBounds bits) 3) : List (AdamWBoundTerm bits) :=
  let zero := DyadicBounds.exact 0 bits
  let one := DyadicBounds.exact 1 bits
  [(#v[one, zero, zero], B.get 0), (#v[zero, one, zero], B.get 1), (#v[zero, zero, one], B.get 2)]

theorem adamwAxisTerms_sound {B : Vector (DyadicBounds bits) 3} {v : Fin 3 → ℝ}
    (h : ∀ i, (B.get i).Holds (v i)) :
    ∃ ts, List.Forall₂ AdamWBoundTerm.Encloses (adamwAxisTerms B) ts ∧ adamwTermSum ts = v := by
  have h₀ : (DyadicBounds.exact 0 bits).Holds (0 : ℝ) := by
    simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  have h₁ : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  refine ⟨[(![1, 0, 0], v 0), (![0, 1, 0], v 1), (![0, 0, 1], v 2)], ?_, ?_⟩
  · refine .cons ⟨fun i => ?_, h 0⟩ (.cons ⟨fun i => ?_, h 1⟩ (.cons ⟨fun i => ?_, h 2⟩ .nil)) <;>
      fin_cases i <;> first | exact h₀ | exact h₁
  · funext i
    fin_cases i <;> simp [adamwTermSum]

/-- Retain the most recent sources and project only older sources to a box. -/
def compressAdamWTerms (bs : List (AdamWBoundTerm bits)) : List (AdamWBoundTerm bits) :=
  if bs.length ≤ 64 then bs
  else bs.take 61 ++ adamwAxisTerms (adamwTermSumBounds (bs.drop 61))

private theorem splitAdamWTerms {bs : List (AdamWBoundTerm bits)} {ts : List AdamWTerm}
    (h : List.Forall₂ AdamWBoundTerm.Encloses bs ts) (n : ℕ) :
    List.Forall₂ AdamWBoundTerm.Encloses (bs.take n) (ts.take n) ∧
      List.Forall₂ AdamWBoundTerm.Encloses (bs.drop n) (ts.drop n) := by
  induction h generalizing n with
  | nil => simp
  | cons h₁ h₂ ih =>
    cases n with
    | zero => exact ⟨.nil, .cons h₁ h₂⟩
    | succ n =>
      obtain ⟨ht, hd⟩ := ih n
      exact ⟨.cons h₁ ht, hd⟩

theorem appendAdamWTerms {bs cs : List (AdamWBoundTerm bits)} {ts us : List AdamWTerm}
    (h : List.Forall₂ AdamWBoundTerm.Encloses bs ts)
    (h' : List.Forall₂ AdamWBoundTerm.Encloses cs us) :
    List.Forall₂ AdamWBoundTerm.Encloses (bs ++ cs) (ts ++ us) := by
  induction h with
  | nil => exact h'
  | cons h₁ _ ih => exact .cons h₁ ih

theorem compressAdamWTerms_sound {bs : List (AdamWBoundTerm bits)} {ts : List AdamWTerm}
    (h : List.Forall₂ AdamWBoundTerm.Encloses bs ts) :
    ∃ us, List.Forall₂ AdamWBoundTerm.Encloses (compressAdamWTerms bs) us ∧
      adamwTermSum us = adamwTermSum ts := by
  unfold compressAdamWTerms
  split
  · exact ⟨ts, h, rfl⟩
  · obtain ⟨ht, hd⟩ := splitAdamWTerms h 61
    obtain ⟨us, hu, he⟩ := adamwAxisTerms_sound (adamwTermSumBounds_sound hd)
    refine ⟨ts.take 61 ++ us, appendAdamWTerms ht hu, ?_⟩
    rw [adamwTermSum_append, he, ← adamwTermSum_append, List.take_append_drop]

end Transformer.Rotate90.CapriMini
