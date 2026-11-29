module

public import Transformer.Rotate90.CapriMini.Defs
public import Transformer.Rotate90.CapriMini.Bounds
public import Batteries.Data.Vector.Lemmas

/-!
# A checked real-arithmetic forward pass for capri-mini

The mask-92 tied input, residual writes and final readout from
`experiments/rotate90_analytic/README.md` are evaluated with outward
dyadic bounds. A successful run encloses the logits of the corresponding
real model. Intermediate arrays materialize the channel bounds once per
layer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

abbrev BoundVector (n : ℕ+) (bits : ℕ := 40) := Vector (Vector (DyadicBounds bits) 2) n
abbrev BoundMatrix (n : ℕ+) (bits : ℕ := 40) := Channel n → Channel n → DyadicBounds bits

variable {pairs depth : ℕ+} {bits : ℕ}

private theorem ofFn_forall₂ {A B : Type*} {R : A → B → Prop} {n : ℕ}
    (f : Fin n → A) (g : Fin n → B) (h : ∀ i, R (f i) (g i)) :
    List.Forall₂ R (List.ofFn f) (List.ofFn g) := by
  induction n with
  | zero => simp [List.ofFn_zero]
  | succ n ih =>
      rw [List.ofFn_succ, List.ofFn_succ]
      exact .cons (h 0) (ih _ _ fun i => h i.succ)

def BoundVector.ofFn (x : Channel pairs → DyadicBounds bits) : BoundVector pairs bits :=
  Vector.ofFn fun i : Fin pairs => Vector.ofFn fun j : Fin 2 => x (i, j)

def BoundVector.get (x : BoundVector pairs bits) (i : Channel pairs) : DyadicBounds bits :=
  (Vector.get x i.1).get i.2

@[simp] theorem BoundVector.get_ofFn (x : Channel pairs → DyadicBounds bits) (i : Channel pairs) :
    (BoundVector.ofFn x).get i = x i := by
  simp [BoundVector.get, BoundVector.ofFn]

def normRadicand (x : BoundVector pairs bits) : DyadicBounds bits :=
  .add (.rational 1 100000 bits)
    (.mul (.sum fun i => ((x.get i).mul (x.get i)).relu)
      (.rational 1 (Fintype.card (Channel pairs) : ℤ) bits))

theorem normRadicand_sound {x : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : ∀ i, (x.get i).Holds (v i)) :
    (normRadicand x).Holds (epsilon + meanSquare v) := by
  have hcard : 0 < (Fintype.card (Channel pairs) : ℤ) := by positivity
  have hsum : (DyadicBounds.sum fun i => ((x.get i).mul (x.get i)).relu).Holds
      (∑ i, (v i)^2) := by
    apply DyadicBounds.sum_sound
    intro i
    simpa [pow_two, max_eq_right (mul_self_nonneg (v i))] using
      DyadicBounds.relu_sound (DyadicBounds.mul_sound (hx i) (hx i))
  unfold normRadicand
  have heps : (DyadicBounds.rational 1 100000 bits).Holds epsilon := by
    simpa [epsilon] using DyadicBounds.rational_sound 1 100000 (by decide) bits
  apply DyadicBounds.add_sound heps
  simpa [meanSquare, div_eq_mul_inv] using
    DyadicBounds.mul_sound hsum (DyadicBounds.rational_sound 1 _ hcard bits)

def normBounds (x : BoundVector pairs bits) : Option (BoundVector pairs bits) :=
  let r := (normRadicand x).sqrt
  if 0 < r.lo then
    let inv := r.recip
    some (BoundVector.ofFn fun i => (x.get i).mul inv)
  else none

private theorem normBounds_sound {x y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : ∀ i, (x.get i).Holds (v i)) (h : normBounds x = some y) :
    ∀ i, (y.get i).Holds (rmsNorm epsilon v i) := by
  unfold normBounds at h
  by_cases hpos : 0 < (normRadicand x).sqrt.lo
  · simp only [ite_eq_left hpos, Option.some.injEq] at h
    subst y
    intro i
    have hrad := rmsNorm_radicand_pos (show 0 < epsilon by norm_num [epsilon]) v
    rw [BoundVector.get_ofFn, rmsNorm, div_eq_mul_inv]
    exact DyadicBounds.mul_sound (hx i)
      (DyadicBounds.recip_sound (DyadicBounds.sqrt_sound (normRadicand_sound hx) hrad.le) hpos)
  · simp [hpos] at h

def blockBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (x : BoundVector pairs bits) : Option (BoundVector pairs bits) := do
  let n ← normBounds x
  let pre := BoundVector.ofFn fun j => .sum fun i => (n.get i).mul (A i j)
  let y ← normBounds pre
  return BoundVector.ofFn fun i => (n.get i).add (gain.mul (y.get i).relu)

private theorem blockBounds_sound {gain : DyadicBounds bits} {α : ℝ}
    {A : BoundMatrix pairs bits} {M : Channel pairs → Channel pairs → ℝ}
    {x y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hα : gain.Holds α) (hA : ∀ i j, (A i j).Holds (M i j))
    (hx : ∀ i, (x.get i).Holds (v i)) (h : blockBounds gain A x = some y) :
    ∀ i, (y.get i).Holds (Scale.block epsilon α M v i) := by
  unfold blockBounds at h
  cases hn : normBounds x with
  | none => simp [hn] at h
  | some n =>
      simp only [hn] at h
      let pre := BoundVector.ofFn fun j => .sum fun i => (n.get i).mul (A i j)
      cases hy : normBounds pre with
      | none => simp [pre, hy] at h
      | some z =>
        have hn' := normBounds_sound hx hn
        have hp : ∀ j, (pre.get j).Holds (dense M (rmsNorm epsilon v) j) := by
          intro j
          rw [show pre.get j = .sum (fun i => (n.get i).mul (A i j)) from BoundVector.get_ofFn _ _]
          exact DyadicBounds.sum_sound fun i => DyadicBounds.mul_sound (hn' i) (hA i j)
        have hz := normBounds_sound hp hy
        change (normBounds pre).bind _ = some y at h
        simp only [hy, Option.bind_some, Option.pure_def, Option.some.injEq] at h
        subst y
        intro i
        rw [BoundVector.get_ofFn]
        exact DyadicBounds.add_sound (hn' i) (DyadicBounds.mul_sound hα (DyadicBounds.relu_sound (hz i)))

def stackBounds (gain : DyadicBounds bits) :
    List (BoundMatrix pairs bits) → BoundVector pairs bits → Option (BoundVector pairs bits)
  | [], v => some v
  | A :: rest, v => (blockBounds gain A v).bind (stackBounds gain rest)

private theorem stackBounds_sound {gain : DyadicBounds bits} {α : ℝ}
    {As : List (BoundMatrix pairs bits)} {Ms : List (Channel pairs → Channel pairs → ℝ)}
    (hα : gain.Holds α)
    (hA : List.Forall₂ (fun A M => ∀ i j, (A i j).Holds (M i j)) As Ms)
    {x y : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : ∀ i, (x.get i).Holds (v i)) (h : stackBounds gain As x = some y) :
    ∀ i, (y.get i).Holds (Scale.stack epsilon α Ms v i) := by
  induction hA generalizing x y v with
  | nil =>
      cases Option.some.inj h
      exact hx
  | @cons A M As Ms hA _ ih =>
      cases hb : blockBounds gain A x with
      | none => simp [stackBounds, hb] at h
      | some z =>
        exact ih (blockBounds_sound hα hA hx hb) (by simpa [stackBounds, hb] using h)

def embeddingBounds (W : Coordinate pairs depth → DyadicBounds bits) (q : Token)
    (i : Channel pairs) : DyadicBounds bits := W (.inl (q, i))

def inputBounds (W : Coordinate pairs depth → DyadicBounds bits) (a b : Token) :
    BoundVector pairs bits :=
  BoundVector.ofFn fun i => (embeddingBounds W a i).add
    (if i.2 = 0 then (embeddingBounds W b (i.1, 1)).neg else embeddingBounds W b (i.1, 0))

theorem inputBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    (a b : Token) (hW : ∀ i, (W i).Holds (w i)) (i : Channel pairs) :
    ((inputBounds W a b).get i).Holds (tiedInput (embedding w) a b i) := by
  simp only [inputBounds, BoundVector.get_ofFn, tiedInput, rotate90]
  apply DyadicBounds.add_sound (hW (.inl (a, i)))
  split
  · exact DyadicBounds.neg_sound (hW (.inl (b, (i.1, 1))))
  · exact hW (.inl (b, (i.1, 0)))

/-- The shipped W12 × 8 gain is exactly 1/4. For any paired capri-mini
shape, supply an enclosure of its real depth multiplier. -/
def logitBounds (W : Coordinate pairs depth → DyadicBounds bits) (gain : DyadicBounds bits)
    (a b : Token) : Option (Token → DyadicBounds bits) := do
  let x ← stackBounds gain (List.ofFn fun j i k => W (.inr (j, i, k))) (inputBounds W a b)
  let h ← normBounds x
  return fun q => .sum fun i => (h.get i).mul (embeddingBounds W q i)

/-- Success of the dyadic forward pass proves a bound on each actual
logit in the real mask-92 model. -/
theorem logitBounds_sound {W : Coordinate pairs depth → DyadicBounds bits} {w : Weights pairs depth}
    {gain : DyadicBounds bits} {z : Token → DyadicBounds bits} (a b : Token)
    (hW : ∀ i, (W i).Holds (w i)) (hg : gain.Holds (residualGain depth))
    (h : logitBounds W gain a b = some z) :
    ∀ q, (z q).Holds (logit w a b q) := by
  unfold logitBounds at h
  let matrices : List (BoundMatrix pairs bits) := List.ofFn fun j i k => W (.inr (j, i, k))
  cases hs : stackBounds gain matrices (inputBounds W a b) with
  | none => simp [matrices, hs] at h
  | some x =>
    change (stackBounds gain matrices (inputBounds W a b)).bind _ = some z at h
    rw [hs] at h
    change (normBounds x).bind (fun f => some (fun q =>
      DyadicBounds.sum fun i => (f.get i).mul (embeddingBounds W q i))) = some z at h
    cases hf : normBounds x with
    | none => simp [hf] at h
    | some f =>
      rw [hf] at h
      change some (fun q => DyadicBounds.sum fun i => (f.get i).mul (embeddingBounds W q i)) =
        some z at h
      injection h with heq
      subst z
      have hmat : List.Forall₂ (fun (M : BoundMatrix pairs bits) A => ∀ i j, (M i j).Holds (A i j))
          matrices (List.ofFn (blockMatrix w)) := by
        apply ofFn_forall₂
        intro j i k
        exact hW (.inr (j, i, k))
      have hn := normBounds_sound (stackBounds_sound hg hmat (inputBounds_sound a b hW) hs) hf
      intro q
      exact DyadicBounds.sum_sound fun i => DyadicBounds.mul_sound (hn i) (hW (.inl (q, i)))

end Transformer.Rotate90.CapriMini.Paired
