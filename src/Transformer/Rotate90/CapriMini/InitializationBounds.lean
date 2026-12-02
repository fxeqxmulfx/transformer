module

public import Transformer.Rotate90.CapriMini.LogFastBounds
public import Transformer.Rotate90.CapriMini.AngleBounds
public import Transformer.Rotate90.CapriMini.Defs
public import Transformer.Rotate90.Reference.FirstHit

/-!
# Directed evaluation of the seeded Box–Muller entries

The seed, coordinate offsets, and 24-bit variates are those of
`Transformer.Rotate90.Reference.normalEntry` and the initializer used by
capri-mini in `experiments/rotate90_analytic/src/data.rs`.
The logarithm gives the radius and dyadic angles give the sine and cosine.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

/-- Evaluate the Box–Muller radius given the 24-bit integer used
for the first uniform variate. -/
def radiusBounds (bits terms uniform : ℕ) : Option (DyadicBounds bits) :=
  if uniform < 2 ^ 24 then
    let remaining : ℕ := 2 ^ 24 - uniform
    let doublings := 24 - (remaining.log2 + 1)
    let argument := DyadicBounds.rational remaining ((2 : ℤ)^24) bits
    (argument.logReplayBounds terms doublings).map fun log =>
      ((DyadicBounds.exact (-2) bits).mul log).sqrt
  else none

theorem radiusBounds_sound {bits terms uniform : ℕ} {b : DyadicBounds bits}
    (h : radiusBounds bits terms uniform = some b) :
    b.Holds (Real.sqrt (-2 * Real.log (1 - (uniform : ℝ) / 2 ^ 24))) := by
  unfold radiusBounds at h
  by_cases hunit : uniform < 2 ^ 24
  · rw [ite_eq_left hunit] at h
    let rem : ℕ := 2 ^ 24 - uniform
    let doublings := 24 - (rem.log2 + 1)
    let a := DyadicBounds.rational rem ((2 : ℤ)^24) bits
    change (a.logReplayBounds terms doublings).map _ = some b at h
    cases hl : a.logReplayBounds terms doublings with
    | none => simp [hl] at h
    | some L =>
      simp [hl] at h
      subst b
      have hcast : (rem : ℝ) = 2^24 - uniform := by
        dsimp only [rem]
        rw [Nat.cast_sub hunit.le, Nat.cast_pow, Nat.cast_ofNat]
      have hh : a.Holds (1 - (uniform : ℝ) / 2 ^ 24) := by
        have hbase : a.Holds ((rem : ℝ) / 2 ^ 24) := by
          have hbase := DyadicBounds.rational_sound rem ((2 : ℤ)^24) (by decide) bits
          norm_num [a] at hbase ⊢
          exact hbase
        rwa [hcast, sub_div, div_self (by positivity : (2 : ℝ)^24 ≠ 0)] at hbase
      have hsmall : 0 < 1 - (uniform : ℝ) / 2^24 := by
        have ht : (uniform : ℝ) < 2^24 := by exact_mod_cast hunit
        have hh := (div_lt_one (by positivity : (0 : ℝ) < 2^24)).2 ht
        linarith
      have hlog := DyadicBounds.logReplayBounds_sound hh hsmall hl
      have hnonpos : Real.log (1 - (uniform : ℝ) / 2^24) ≤ 0 :=
        Real.log_nonpos hsmall.le (sub_le_self _ (by positivity))
      apply DyadicBounds.sqrt_sound
      · exact DyadicBounds.mul_sound (by simpa using DyadicBounds.exact_sound (-2) bits) hlog
      · exact mul_nonneg_of_nonpos_of_nonpos (by norm_num) hnonpos
  · rw [ite_eq_right hunit] at h
    cases h

/-- Use the actual first variate for a coordinate's pair of adjacent
Box–Muller entries. -/
def seededRadiusBounds (bits terms : ℕ) (seed : UInt32) (offset : ℕ) :
    Option (DyadicBounds bits) :=
  let first := 2 * (offset / 2)
  radiusBounds bits terms (Reference.streamWord (Reference.weightSeed seed) first >>> 40)

theorem seededRadiusBounds_sound {bits terms : ℕ} {seed : UInt32} {offset : ℕ}
    {b : DyadicBounds bits} (h : seededRadiusBounds bits terms seed offset = some b) :
    b.Holds (Real.sqrt (-2 * Real.log
      (1 - Reference.unitDraw (Reference.weightSeed seed) (2 * (offset / 2))))) := by
  simpa only [Reference.unitDraw] using radiusBounds_sound h

example : (seededRadiusBounds 128 144 11 0).isSome = true := by decide

structure SeededNormalConstants (bits : ℕ) where
  deviation : DyadicBounds bits
  unitAngles : List (Rotation bits)

def seededNormalConstants {bits : ℕ} (variance : DyadicBounds bits) : SeededNormalConstants bits :=
  ⟨variance.sqrt, (dyadicUnitRotations bits 23).2⟩

def seededNormalPairBoundsWithConstants {bits : ℕ} (constants : SeededNormalConstants bits) (terms : ℕ)
    (seed : UInt32) (offset : ℕ) : Option (DyadicBounds bits × DyadicBounds bits) := do
  let radius ← seededRadiusBounds bits terms seed offset
  let angles := dyadicRotationFromUnits bits constants.unitAngles
    (Reference.streamWord (Reference.weightSeed seed) (2 * (offset / 2) + 1) >>> 40)
  let scale := constants.deviation.mul radius
  return (scale.mul angles.1, scale.mul angles.2)

/-- Enclose adjacent seeded Gaussian entries with one evaluation
of their common radius and angle. -/
def seededNormalPairBounds {bits : ℕ} (variance : DyadicBounds bits) (terms : ℕ)
    (seed : UInt32) (offset : ℕ) : Option (DyadicBounds bits × DyadicBounds bits) :=
  seededNormalPairBoundsWithConstants (seededNormalConstants variance) terms seed offset

/-- Select the component associated with the coordinate in the seed layout. -/
def seededNormalBounds {bits : ℕ} (variance : DyadicBounds bits) (terms : ℕ)
    (seed : UInt32) (offset : ℕ) : Option (DyadicBounds bits) :=
  (seededNormalPairBounds variance terms seed offset).map fun r =>
    if offset % 2 = 0 then r.1 else r.2

theorem seededNormalBounds_sound {bits terms offset : ℕ} {seed : UInt32}
    {variance b : DyadicBounds bits} {v : ℝ} (hv : variance.Holds v) (hv0 : 0 ≤ v)
    (h : seededNormalBounds variance terms seed offset = some b) :
    b.Holds (Reference.normalEntry (Reference.weightSeed seed) offset v) := by
  cases hr : seededRadiusBounds bits terms seed offset with
  | none => simp [seededNormalBounds, seededNormalPairBounds, seededNormalPairBoundsWithConstants, hr] at h
  | some radius =>
    have hScale := DyadicBounds.mul_sound (DyadicBounds.sqrt_sound hv hv0)
      (seededRadiusBounds_sound hr)
    have hAngle := uniformAngleBounds_sound bits
      (Reference.streamWord (Reference.weightSeed seed) (2 * (offset / 2) + 1) >>> 40)
    by_cases he : offset % 2 = 0
    · simp [seededNormalBounds, seededNormalPairBounds, seededNormalPairBoundsWithConstants, hr, he] at h
      subst b
      simpa only [Reference.normalEntry, he, ite_true, Reference.unitDraw, seededNormalConstants, uniformAngleBounds] using
        DyadicBounds.mul_sound hScale hAngle.1
    · simp [seededNormalBounds, seededNormalPairBounds, seededNormalPairBoundsWithConstants, hr, he] at h
      subst b
      simpa only [Reference.normalEntry, he, ite_false, Reference.unitDraw, seededNormalConstants, uniformAngleBounds] using
        DyadicBounds.mul_sound hScale hAngle.2

def initialWeightGuardBits : ℕ := 32

def initialWeightConstants (pairs : ℕ+) (bits : ℕ) : SeededNormalConstants (bits + initialWeightGuardBits) :=
  seededNormalConstants (DyadicBounds.rational 2 (Paired.width pairs) (bits + initialWeightGuardBits))

/-- Use extra fractional bits for the radii and rotations. Round the two
finished entries outward once onto the training grid. -/
def initialWeightPairBoundsWithConstants {bits : ℕ} (constants : SeededNormalConstants (bits + initialWeightGuardBits))
    (terms : ℕ) (seed : UInt32) (offset : ℕ) : Option (DyadicBounds bits × DyadicBounds bits) :=
  (seededNormalPairBoundsWithConstants constants (terms + initialWeightGuardBits) seed offset).map fun (b, c) =>
    (b.trimPrecision, c.trimPrecision)

/-- Enclose a coordinate of the actual capri-mini initialization.
Both groups use variance two divided by the real width. -/
def initialWeightBounds {pairs depth : ℕ+} (bits terms : ℕ) (seed : UInt32)
    (i : Paired.Coordinate pairs depth) : Option (DyadicBounds bits) :=
  let offset := Paired.coordinateOffset i
  (initialWeightPairBoundsWithConstants (initialWeightConstants pairs bits) terms seed offset).map fun b =>
    if offset % 2 = 0 then b.1 else b.2

theorem initialWeightBounds_eq_trim {pairs depth : ℕ+} (bits terms : ℕ) (seed : UInt32)
    (i : Paired.Coordinate pairs depth) :
    initialWeightBounds bits terms seed i =
      (seededNormalBounds (.rational 2 (Paired.width pairs) (bits + initialWeightGuardBits))
        (terms + initialWeightGuardBits) seed (Paired.coordinateOffset i)).map DyadicBounds.trimPrecision := by
  unfold initialWeightBounds initialWeightPairBoundsWithConstants initialWeightConstants
    seededNormalBounds seededNormalPairBounds
  by_cases he : Paired.coordinateOffset i % 2 = 0 <;> simp [Option.map_map, Function.comp_def, he]

theorem initialWeightBounds_sound {pairs depth : ℕ+} {bits terms : ℕ}
    {seed : UInt32} {i : Paired.Coordinate pairs depth} {b : DyadicBounds bits}
    (h : initialWeightBounds bits terms seed i = some b) :
    b.Holds (Paired.initialWeights pairs depth seed i) := by
  rw [initialWeightBounds_eq_trim] at h
  let variance := DyadicBounds.rational 2 (Paired.width pairs) (bits + initialWeightGuardBits)
  cases hFine : seededNormalBounds variance (terms + initialWeightGuardBits) seed (Paired.coordinateOffset i) with
  | none =>
    simp only [variance] at hFine
    simp [hFine] at h
  | some fine =>
    simp only [variance] at hFine
    simp only [hFine, Option.map_some, Option.some.injEq] at h
    subst b
    apply DyadicBounds.trimPrecision_sound
    apply seededNormalBounds_sound _ (NNReal.coe_nonneg _) hFine
    have hw : 0 < (Paired.width pairs : ℤ) := by
      exact_mod_cast (show 0 < Paired.width pairs by unfold Paired.width; positivity)
    have hv := DyadicBounds.rational_sound 2 (Paired.width pairs) hw (bits + initialWeightGuardBits)
    simpa [Paired.initialVariance] using hv

example : (seededNormalBounds (.rational 1 6 128) 144 11 0).isSome = true := by decide

end Transformer.Rotate90.CapriMini
