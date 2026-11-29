module

public import Transformer.Rotate90.CapriMini.Defs
public import Transformer.Rotate90.CapriMini.DotProductBounds
public import Batteries.Data.Vector.Lemmas

/-!
# Dyadic bounds for channel vectors, dense maps, and RMSNorm

The capri-mini forward and backward passes share the same normalization
frames. Each frame stores its normalized vector and inverse RMS.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

abbrev BoundVector (n : ℕ+) (bits : ℕ := 40) := Vector (Vector (DyadicBounds bits) 2) n
abbrev BoundMatrix (n : ℕ+) (bits : ℕ := 40) := Channel n → Channel n → DyadicBounds bits

variable {pairs : ℕ+} {bits : ℕ}

def BoundVector.ofFn (x : Channel pairs → DyadicBounds bits) : BoundVector pairs bits :=
  Vector.ofFn fun i : Fin pairs => Vector.ofFn fun j : Fin 2 => x (i, j)

def BoundVector.get (x : BoundVector pairs bits) (i : Channel pairs) : DyadicBounds bits :=
  (Vector.get x i.1).get i.2

@[simp] theorem BoundVector.get_ofFn (x : Channel pairs → DyadicBounds bits) (i : Channel pairs) :
    (BoundVector.ofFn x).get i = x i := by
  simp [BoundVector.get, BoundVector.ofFn]

def BoundVector.Encloses (X : BoundVector pairs bits) (x : Channel pairs → ℝ) : Prop :=
  ∀ i, (X.get i).Holds (x i)

def BoundMatrix.Encloses (A : BoundMatrix pairs bits) (M : Channel pairs → Channel pairs → ℝ) :
    Prop := ∀ i j, (A i j).Holds (M i j)

def dyadicIntersection (A B : DyadicBounds bits) : DyadicBounds bits :=
  ⟨max A.lo B.lo, min A.hi B.hi⟩

theorem dyadicIntersection_sound {A B : DyadicBounds bits} {x : ℝ}
    (hA : A.Holds x) (hB : B.Holds x) : (dyadicIntersection A B).Holds x := by
  simp only [dyadicIntersection, DyadicBounds.Holds, Int.cast_max, Int.cast_min]
  exact ⟨max_le hA.1 hB.1, le_min hA.2 hB.2⟩

/-- Intersect enclosures of the same cotangent, coordinate by coordinate. -/
def BoundVector.intersect (A B : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun i => dyadicIntersection (A.get i) (B.get i)

theorem BoundVector.intersect_sound {A B : BoundVector pairs bits} {x : Channel pairs → ℝ}
    (hA : A.Encloses x) (hB : B.Encloses x) : (A.intersect B).Encloses x := fun i => by
  simpa only [intersect, get_ofFn] using dyadicIntersection_sound (hA i) (hB i)

def meanSquareBounds (x : BoundVector pairs bits) : DyadicBounds bits :=
  (DyadicBounds.sum fun i => ((x.get i).mul (x.get i)).relu).mul
    (.rational 1 (Fintype.card (Channel pairs) : ℤ) bits)

theorem meanSquareBounds_sound {x : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : x.Encloses v) : (meanSquareBounds x).Holds (meanSquare v) := by
  have hcard : 0 < (Fintype.card (Channel pairs) : ℤ) := by positivity
  have hsum : (DyadicBounds.sum fun i => ((x.get i).mul (x.get i)).relu).Holds
      (∑ i, (v i)^2) := by
    apply DyadicBounds.sum_sound
    intro i
    simpa [pow_two, max_eq_right (mul_self_nonneg (v i))] using
      DyadicBounds.relu_sound (DyadicBounds.mul_sound (hx i) (hx i))
  unfold meanSquareBounds
  simpa [meanSquare, div_eq_mul_inv] using
    DyadicBounds.mul_sound hsum (DyadicBounds.rational_sound 1 _ hcard bits)

def normRadicand (x : BoundVector pairs bits) : DyadicBounds bits :=
  (DyadicBounds.rational 1 100000 bits).add (meanSquareBounds x)

theorem normRadicand_sound {x : BoundVector pairs bits} {v : Channel pairs → ℝ}
    (hx : x.Encloses v) : (normRadicand x).Holds (epsilon + meanSquare v) := by
  have heps : (DyadicBounds.rational 1 100000 bits).Holds epsilon := by
    simpa [epsilon] using DyadicBounds.rational_sound 1 100000 (by decide) bits
  exact DyadicBounds.add_sound heps (meanSquareBounds_sound hx)

def denseBounds (A : BoundMatrix pairs bits) (X : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun j => DyadicBounds.dotBounds X.get (fun i => A i j)

theorem denseBounds_sound {A : BoundMatrix pairs bits} {X : BoundVector pairs bits}
    {M : Channel pairs → Channel pairs → ℝ} {x : Channel pairs → ℝ}
    (hA : A.Encloses M) (hX : X.Encloses x) : (denseBounds A X).Encloses (dense M x) := fun j => by
  rw [denseBounds, BoundVector.get_ofFn, dense]
  exact DyadicBounds.dotBounds_sound hX (fun i => hA i j)

/-- Cached values used by a normalization and its backward pass. -/
structure NormFrame (pairs : ℕ+) (bits : ℕ) where
  value : BoundVector pairs bits
  inverse : DyadicBounds bits

def NormFrame.Encloses (F : NormFrame pairs bits) (x : Channel pairs → ℝ) : Prop :=
  (∀ i, (F.value.get i).Holds (rmsNorm epsilon x i)) ∧
    F.inverse.Holds (Real.sqrt (epsilon + meanSquare x))⁻¹

def normFrame (X : BoundVector pairs bits) : Option (NormFrame pairs bits) :=
  let r := (normRadicand X).sqrt
  if 0 < r.lo then
    let inverse := r.recip
    some ⟨BoundVector.ofFn fun i => (X.get i).mul inverse, inverse⟩
  else none

theorem normFrame_sound {X : BoundVector pairs bits} {F : NormFrame pairs bits}
    {x : Channel pairs → ℝ} (hx : ∀ i, (X.get i).Holds (x i)) (h : normFrame X = some F) :
    F.Encloses x := by
  unfold normFrame at h
  by_cases hp : 0 < (normRadicand X).sqrt.lo
  · simp only [ite_eq_left hp, Option.some.injEq] at h
    subst F
    have hr := rmsNorm_radicand_pos (show 0 < epsilon by norm_num [epsilon]) x
    have hi := DyadicBounds.recip_sound
      (DyadicBounds.sqrt_sound (normRadicand_sound hx) hr.le) hp
    refine ⟨fun i => ?_, hi⟩
    simp only [BoundVector.get_ofFn, rmsNorm, div_eq_mul_inv]
    exact DyadicBounds.mul_sound (hx i) hi
  · rw [ite_eq_right hp] at h
    cases h

end Transformer.Rotate90.CapriMini.Paired
