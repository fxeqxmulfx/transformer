module

public import Transformer.Rotate90.CapriMini.DifferenceMatrixBounds
public import Transformer.Rotate90.CapriMini.ReadoutSecant

/-!
# Transport the tied readout's weight offsets

The softmax readout in `experiments/rotate90_analytic/src/stacks/program.rs`
has a direct embedding cotangent and a contribution through the scores.
The output norm and every earlier adjoint multiply both contributions by
the same matrix. Compose that matrix before multiplying each row offset.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Matrix

variable {pairs : ℕ+} {bits small : ℕ}

structure ReadoutWeightOffset (pairs : ℕ+) where
  projection : Matrix (Channel pairs) (Channel pairs) ℝ
  logits : Token → Channel pairs → ℝ
  hidden : Channel pairs → ℝ
  offsets : Token → Channel pairs → ℝ
  residual : Token → ℝ

structure BoundReadoutWeightOffset (pairs : ℕ+) (bits : ℕ) where
  projection : BlockCoefficientColumns pairs (weightOffsetCoefficientBits bits)
  logits : Vector (BoundVector pairs (weightOffsetCoefficientBits bits)) 97
  hidden : BoundVector pairs (weightOffsetCoefficientBits bits)
  offsets : Vector (BoundVector pairs bits) 97
  residual : Vector (DyadicBounds (weightOffsetCoefficientBits bits)) 97

noncomputable def ReadoutWeightOffset.value (r : ReadoutWeightOffset pairs) : Channel pairs → ℝ :=
  r.projection.mulVec (∑ q : Token, fun i =>
    r.residual q * r.offsets q i + r.logits q i * ∑ j, r.hidden j * r.offsets q j)

def BoundReadoutWeightOffset.Encloses (R : BoundReadoutWeightOffset pairs bits) (r : ReadoutWeightOffset pairs) : Prop :=
  R.projection.Encloses r.projection ∧ (∀ q, (R.logits.get q).Encloses (r.logits q)) ∧
    R.hidden.Encloses r.hidden ∧ (∀ q, (R.offsets.get q).Encloses (r.offsets q)) ∧
    ∀ q, (R.residual.get q).Holds (r.residual q)

def BoundReadoutWeightOffset.ofFullGrid (P : BlockCoefficientColumns pairs bits)
    (B : Vector (BoundVector pairs bits) 97) (H : BoundVector pairs bits)
    (V : Vector (BoundVector pairs bits) 97) (D : Vector (DyadicBounds bits) 97) :
    BoundReadoutWeightOffset pairs bits :=
  let h : weightOffsetCoefficientBits bits ≤ bits := min_le_right _ _
  ⟨P.trim h, B.map (·.trim h), H.trim h, V, D.map (trimDyadicBounds · h)⟩

theorem BoundReadoutWeightOffset.ofFullGrid_sound {P : BlockCoefficientColumns pairs bits}
    {B V : Vector (BoundVector pairs bits) 97} {H : BoundVector pairs bits} {D : Vector (DyadicBounds bits) 97}
    {r : ReadoutWeightOffset pairs} (hP : P.Encloses r.projection) (hB : ∀ q, (B.get q).Encloses (r.logits q))
    (hH : H.Encloses r.hidden) (hV : ∀ q, (V.get q).Encloses (r.offsets q))
    (hD : ∀ q, (D.get q).Holds (r.residual q)) : (ofFullGrid P B H V D).Encloses r := by
  let h : weightOffsetCoefficientBits bits ≤ bits := min_le_right _ _
  refine ⟨BlockCoefficientColumns.trim_sound h hP, ?_, BoundVector.trim_sound h hH, hV, ?_⟩
  · intro q
    simpa only [ofFullGrid, Vector.get_map] using BoundVector.trim_sound h (hB q)
  · intro q
    simpa only [ofFullGrid, Vector.get_map] using trimDyadicBounds_sound h (hD q)

def projectedTableEffectBounds (P : BlockCoefficientColumns pairs small)
    (B H : BoundVector pairs small) (V : BoundVector pairs bits) (D : DyadicBounds small) :
    BoundVector pairs bits :=
  let projected := P.applyBounds B
  BoundVector.ofFn fun i => DyadicBounds.mixedDotBounds (fun j =>
    (D.mul (P.get i j)).add ((projected.get i).mul (H.get j))) V.get

theorem projectedTableEffectBounds_sound
    {P : BlockCoefficientColumns pairs small} {B H : BoundVector pairs small} {V : BoundVector pairs bits}
    {D : DyadicBounds small} {p : Matrix (Channel pairs) (Channel pairs) ℝ}
    {b h v : Channel pairs → ℝ} {d : ℝ}
    (hP : P.Encloses p) (hB : B.Encloses b) (hH : H.Encloses h) (hV : V.Encloses v) (hD : D.Holds d) :
    (projectedTableEffectBounds P B H V D).Encloses
      (p.mulVec fun j => d * v j + b j * ∑ k, h k * v k) := by
  rw [← projectedReadoutTableMatrix_mulVec]
  intro i
  rw [projectedTableEffectBounds, BoundVector.get_ofFn]
  exact DyadicBounds.mixedDotBounds_sound (fun j =>
    DyadicBounds.add_sound (DyadicBounds.mul_sound hD (hP i j))
      (DyadicBounds.mul_sound (BlockCoefficientColumns.applyBounds_sound hP hB i) (hH j))) hV

def BoundReadoutWeightOffset.evaluate (R : BoundReadoutWeightOffset pairs bits) : BoundVector pairs bits :=
  let table := R.logits.map R.projection.applyBounds
  .ofFn fun i => DyadicBounds.mixedDotBoundsSum (fun q j =>
    ((R.residual.get q).mulUnrounded (R.projection.get i j)).add
      (((table.get q).get i).mulUnrounded (R.hidden.get j))) (fun q j => (R.offsets.get q).get j)

theorem BoundReadoutWeightOffset.evaluate_sound {R : BoundReadoutWeightOffset pairs bits}
    {r : ReadoutWeightOffset pairs} (hR : R.Encloses r) : R.evaluate.Encloses r.value := by
  intro i
  rw [evaluate, BoundVector.get_ofFn, ReadoutWeightOffset.value, Matrix.mulVec_sum, Finset.sum_apply]
  simp_rw [← projectedReadoutTableMatrix_mulVec]
  simp only [Matrix.mulVec, dotProduct, projectedReadoutTableMatrix]
  apply DyadicBounds.mixedDotBoundsSum_sound _ hR.2.2.2.1
  intro q j
  rw [Vector.get_map]
  exact DyadicBounds.add_sound (DyadicBounds.mulUnrounded_sound (hR.2.2.2.2 q) (hR.1 i j))
    (DyadicBounds.mulUnrounded_sound (BlockCoefficientColumns.applyBounds_sound hR.1 (hR.2.1 q) i) (hR.2.2.1 j))

def BoundReadoutWeightOffset.transport (R : BoundReadoutWeightOffset pairs bits)
    (M : BlockCoefficientColumns pairs bits) (s : DyadicBounds bits) : BoundReadoutWeightOffset pairs bits :=
  let h : weightOffsetCoefficientBits bits ≤ bits := min_le_right _ _
  {R with projection := scaleColumns (trimDyadicBounds s h) ((M.trim h).mul R.projection)}

theorem BoundReadoutWeightOffset.transport_sound {R : BoundReadoutWeightOffset pairs bits}
    {M : BlockCoefficientColumns pairs bits} {s : DyadicBounds bits}
    {r : ReadoutWeightOffset pairs} {m : Matrix (Channel pairs) (Channel pairs) ℝ} {t : ℝ}
    (hR : R.Encloses r) (hM : M.Encloses m) (hs : s.Holds t) :
    (R.transport M s).Encloses {r with projection := t • (m * r.projection)} := by
  let h : weightOffsetCoefficientBits bits ≤ bits := min_le_right _ _
  exact ⟨scaleColumns_sound (trimDyadicBounds_sound h hs)
    (BlockCoefficientColumns.mul_sound (BlockCoefficientColumns.trim_sound h hM) hR.1), hR.2⟩

/-- A direct interval is available when the reverse pass loses its reference. -/
inductive BoundCotangentRemainder (pairs : ℕ+) (bits : ℕ)
  | interval : BoundVector pairs bits → BoundCotangentRemainder pairs bits
  | readout : BoundReadoutWeightOffset pairs bits → BoundCotangentRemainder pairs bits

def BoundCotangentRemainder.Encloses (R : BoundCotangentRemainder pairs bits) (u : Channel pairs → ℝ) : Prop :=
  match R with
  | .interval V => V.Encloses u
  | .readout O => ∃ o, O.Encloses o ∧ u = o.value

def BoundCotangentRemainder.evaluate : BoundCotangentRemainder pairs bits → BoundVector pairs bits
  | .interval V => V
  | .readout O => O.evaluate

theorem BoundCotangentRemainder.evaluate_sound {R : BoundCotangentRemainder pairs bits}
    {u : Channel pairs → ℝ} (hR : R.Encloses u) : R.evaluate.Encloses u := by
  cases R with
  | interval => exact hR
  | readout O =>
    obtain ⟨o, hO, rfl⟩ := hR
    exact BoundReadoutWeightOffset.evaluate_sound hO

def BoundCotangentRemainder.transport (R : BoundCotangentRemainder pairs bits)
    (M : BlockCoefficientColumns pairs bits) (s : DyadicBounds bits) : BoundCotangentRemainder pairs bits :=
  match R with
  | .interval V => .interval (M.scaledApply s V)
  | .readout O => .readout (O.transport M s)

theorem BoundCotangentRemainder.transport_sound {R : BoundCotangentRemainder pairs bits}
    {M : BlockCoefficientColumns pairs bits} {s : DyadicBounds bits}
    {u : Channel pairs → ℝ} {m : Matrix (Channel pairs) (Channel pairs) ℝ} {t : ℝ}
    (hR : R.Encloses u) (hM : M.Encloses m) (hs : s.Holds t) :
    (R.transport M s).Encloses (t • m.mulVec u) := by
  cases R with
  | interval =>
    exact BlockCoefficientColumns.scaledApply_sound hM hs hR
  | readout O =>
    obtain ⟨o, hO, rfl⟩ := hR
    refine ⟨_, BoundReadoutWeightOffset.transport_sound hO hM hs, ?_⟩
    simp only [ReadoutWeightOffset.value, Matrix.smul_mulVec, Matrix.mulVec_mulVec]

set_option maxRecDepth 12000 in
example :
    let P := BlockCoefficientColumns.identity 1 40
    let H : BoundVector 1 40 := .ofFn fun i => .exact (if i.2 = 0 then 1 else 0) 40
    let offsets : Vector (BoundVector 1 40) 97 := .ofFn fun q =>
      .ofFn fun i => if q = 0 ∧ i.2 = 0 then ⟨-16, 16⟩ else .exact 0 40
    let R := BoundReadoutWeightOffset.ofFullGrid P (.ofFn fun _ => H) H offsets (.ofFn fun _ => .exact (-1) 40)
    let transported := R.transport (.ofFn fun _ _ => .exact 1 40) (.exact 2 40)
    let value := transported.evaluate.get (0, 1)
    value.lo = 0 ∧ value.hi = 0 := by
  decide +kernel

end Transformer.Rotate90.CapriMini.Paired
