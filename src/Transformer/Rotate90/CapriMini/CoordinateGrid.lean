module

public import Transformer.Rotate90.CapriMini.Defs
public import Batteries.Data.Vector.Lemmas

/-!
# Materialize all coordinates of W12 × 8

The table contains 97 × 12 scalars, followed by eight 12 × 12
matrices in layer and row order. Caching through this indexing
prevents re-evaluation of old gradient expressions at each access.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

/-- The W12 × 8 row-major position of a parameter. -/
def coordinateIndex (i : Coordinate 6 8) : Fin 2316 :=
  ⟨coordinateOffset i, by
    rcases i with ⟨q, i, j⟩ | ⟨t, ⟨i, j⟩, ⟨k, l⟩⟩
    · have hq := q.isLt
      have hi : i.val < 6 := i.isLt
      have hj := j.isLt
      change q.val * 12 + (2 * i.val + j.val) < 2316
      omega
    · have ht : t.val < 8 := t.isLt
      have hi : i.val < 6 := i.isLt
      have hj := j.isLt
      have hk : k.val < 6 := k.isLt
      have hl := l.isLt
      change 1164 + t.val * 144 + (2 * i.val + j.val) * 12 + (2 * k.val + l.val) < 2316
      omega⟩

def channelAt (i : ℕ) (h : i < 12) : Channel 6 :=
  (⟨i / 2, by change i / 2 < 6; omega⟩, ⟨i % 2, by omega⟩)

/-- The coordinate stored at a W12 × 8 row-major position. -/
def coordinateAt (i : Fin 2316) : Coordinate 6 8 :=
  if h : i.val < 1164 then
    .inl (⟨i.val / 12, by omega⟩, channelAt (i.val % 12) (by omega))
  else
    let j := i.val - 1164
    have hj : j < 1152 := by have := i.isLt; omega
    .inr (⟨j / 144, by change j / 144 < 8; omega⟩,
      channelAt ((j % 144) / 12) (by omega), channelAt (j % 12) (by omega))

@[simp] theorem coordinateAt_index (i : Coordinate 6 8) : coordinateAt (coordinateIndex i) = i := by
  rcases i with ⟨q, i, j⟩ | ⟨t, ⟨i, j⟩, ⟨k, l⟩⟩
  · have hq := q.isLt
    have hi : i.val < 6 := i.isLt
    have hj := j.isLt
    have hoff : (coordinateIndex (.inl (q, i, j))).val = q.val * 12 + (2 * i.val + j.val) := rfl
    rw [coordinateAt, dite_eq_left (by rw [hoff]; omega)]
    apply congrArg Sum.inl
    apply Prod.ext
    · apply Fin.ext
      simp only [hoff]
      omega
    · apply Prod.ext <;> apply Fin.ext <;> simp only [channelAt, hoff] <;> omega
  · have ht : t.val < 8 := t.isLt
    have hi : i.val < 6 := i.isLt
    have hj := j.isLt
    have hk : k.val < 6 := k.isLt
    have hl := l.isLt
    have hoff : (coordinateIndex (.inr (t, (i, j), (k, l)))).val =
        1164 + t.val * 144 + (2 * i.val + j.val) * 12 + (2 * k.val + l.val) := rfl
    rw [coordinateAt, dite_eq_right (by rw [hoff]; omega)]
    apply congrArg Sum.inr
    apply Prod.ext
    · apply Fin.ext
      simp only [hoff]
      omega
    · apply Prod.ext <;> apply Prod.ext <;> apply Fin.ext <;> simp only [channelAt, hoff] <;> omega

/-- Evaluate all optional coordinate results once. A successful
materialization returns the values supplied by the original function. -/
def packCoordinates {A : Type*} [Inhabited A] (f : Coordinate 6 8 → Option A) :
    Option (Vector A 2316) :=
  let results := Vector.ofFn fun i => f (coordinateAt i)
  if (List.finRange 2316).all fun i => (results.get i).isSome then
    some (results.map fun a => a.getD default)
  else none

theorem packCoordinates_get {A : Type*} [Inhabited A] {f : Coordinate 6 8 → Option A}
    {v : Vector A 2316} (h : packCoordinates f = some v) (i : Coordinate 6 8) :
    f i = some (v.get (coordinateIndex i)) := by
  let results := Vector.ofFn fun j => f (coordinateAt j)
  change (if ((List.finRange 2316).all fun j => (results.get j).isSome) = true then
    some (results.map fun a => a.getD default) else none) = some v at h
  by_cases hall : ((List.finRange 2316).all fun j => (results.get j).isSome) = true
  · rw [ite_eq_left hall, Option.some.injEq] at h
    subst v
    have hf := List.all_eq_true.1 hall (coordinateIndex i) (List.mem_finRange _)
    cases he : f i with
    | none => simp [results, he] at hf
    | some a => simp [results, he]
  · rw [ite_eq_right hall] at h
    cases h

/-- Assemble a packed result from independently checked grid entries. -/
theorem packCoordinates_of_get {A : Type*} [Inhabited A] {f : Coordinate 6 8 → Option A}
    {v : Vector A 2316} (h : ∀ i, f (coordinateAt i) = some (v.get i)) :
    packCoordinates f = some v := by
  let results := Vector.ofFn fun i => f (coordinateAt i)
  have hSome : ((List.finRange 2316).all fun j => (results.get j).isSome) = true := by
    apply List.all_eq_true.2
    intro j _
    simp [results, h j]
  change (if ((List.finRange 2316).all fun j => (results.get j).isSome) = true then
    some (results.map fun a => a.getD default) else none) = some v
  rw [ite_eq_left hSome, Option.some.injEq]
  apply Vector.ext
  intro j hj
  rw [Vector.getElem_map]
  change (results.get ⟨j, hj⟩).getD default = v.get ⟨j, hj⟩
  simp only [results, Vector.get_ofFn, h, Option.getD_some]

example : packCoordinates (fun _ => some (7 : ℕ)) = some (Vector.replicate 2316 7) := by
  apply packCoordinates_of_get
  intro i
  simp

end Transformer.Rotate90.CapriMini.Paired
