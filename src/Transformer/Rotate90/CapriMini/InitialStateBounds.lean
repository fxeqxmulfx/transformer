module

public import Transformer.Rotate90.CapriMini.InitializationBounds
public import Transformer.Rotate90.CapriMini.Training

/-!
# A total enclosure of the capri-mini initial weights

The exact-real initialization in Training.lean uses the adjacent Box–Muller
pairs from the lab's seeded stream. The 24-bit input is an exact grid
point when the certificate uses at least 24 fractional bits. The
logarithm range check then succeeds at every coordinate and seed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open DyadicBounds

/-- The shifted SplitMix64 word is a 24-bit integer. -/
theorem initialUniformHighBits_lt (state offset : ℕ) : Reference.streamWord state offset >>> 40 < 2^24 := by
  let z := Reference.stateAfter state (offset + 1)
  let z₁ := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9 % 2^64
  let z₂ := (z₁ ^^^ (z₁ >>> 27)) * 0x94D049BB133111EB % 2^64
  have h₂ : z₂ < 2^64 := Nat.mod_lt _ (by decide)
  have hWord : z₂ ^^^ (z₂ >>> 31) < 2^64 :=
    Nat.xor_lt_two_pow h₂ ((Nat.shiftRight_le z₂ 31).trans_lt h₂)
  change (z₂ ^^^ (z₂ >>> 31)) >>> 40 < 2^24
  rw [Nat.shiftRight_eq_div_pow, Nat.div_lt_iff_lt_mul (by decide : 0 < 2^40)]
  exact hWord

private theorem rational_pow_point (bits n : ℕ) (k : ℤ) (hn : n ≤ bits) :
    rational k ((2 : ℤ)^n) bits = ⟨k * 2^(bits - n), k * 2^(bits - n)⟩ := by
  have hscale : scaleAt bits = (2 : ℤ)^(bits - n) * 2^n := by
    rw [scaleAt, ← pow_add, Nat.sub_add_cancel hn]
  have hne : (2 : ℤ)^n ≠ 0 := by positivity
  simp only [rational, hscale, ← mul_assoc, Int.mul_ediv_cancel _ hne, ceilDiv,
    ← Int.neg_mul, neg_neg]

private theorem exact_mul_point (bits : ℕ) (k v : ℤ) :
    (exact k bits).mul ⟨v, v⟩ = ⟨k * v, k * v⟩ := by
  have hs : scaleAt bits ≠ 0 := (scaleAt_pos_int bits).ne'
  have e : k * scaleAt bits * v = k * v * scaleAt bits := by ring
  simp only [mul_eq_div_scale, exact, lowerProduct, upperProduct, ceilDiv, min_self, max_self, e,
    Int.mul_ediv_cancel _ hs, ← Int.neg_mul, neg_neg]

private theorem radiusBounds_total (bits terms uniform : ℕ) (hbits : 24 ≤ bits)
    (hunit : uniform < 2^24) : (radiusBounds bits terms uniform).isSome = true := by
  let rem : ℕ := 2^24 - uniform
  let d := 24 - (rem.log2 + 1)
  let n := 2^d * rem
  have hrem : 0 < rem := Nat.sub_pos_of_lt hunit
  have hu : rem ≤ 2^24 := Nat.sub_le _ _
  have hhi : n ≤ 2^24 := by
    unfold n d
    by_cases h : rem.log2 + 1 ≤ 24
    · have hh := Nat.mul_le_mul_left (2^(24 - (rem.log2 + 1))) (Nat.lt_log2_self (n := rem)).le
      rwa [← pow_add, Nat.sub_add_cancel h] at hh
    · rw [Nat.sub_eq_zero_of_le (by omega), pow_zero, one_mul]
      exact hu
  have hlo : 2^23 ≤ n := by
    have hh := Nat.mul_le_mul_left (2^d) (Nat.log2_self_le hrem.ne')
    rw [← pow_add] at hh
    have he : 23 ≤ d + rem.log2 := by dsimp only [d]; omega
    exact (Nat.pow_le_pow_right (by decide : 0 < 2) he).trans hh
  unfold radiusBounds
  rw [ite_eq_left hunit]
  change ((logReplayBounds (rational rem ((2 : ℤ)^24) bits) terms d).map _).isSome = true
  rw [Option.isSome_map]
  apply logReplayBounds_isSome
  rw [logBounds, rational_pow_point bits 24 _ hbits, exact_mul_point]
  let S := (scaleAt bits : ℤ)
  let F := (2 : ℤ)^(bits - 24)
  have hS : S = 2^24 * F := by
    rw [show S = 2^bits by rfl, ← pow_add, Nat.add_sub_of_le hbits]
  have hF : 0 ≤ F := by positivity
  have hnlo : (2 : ℤ)^23 ≤ n := by exact_mod_cast hlo
  have hnhi : (n : ℤ) ≤ 2^24 := by exact_mod_cast hhi
  have guard : -S ≤ 2 * (S - (n : ℤ) * F) ∧ 2 * (S - (n : ℤ) * F) ≤ S := by
    have h₁ := mul_le_mul_of_nonneg_right hnlo hF
    have h₂ := mul_le_mul_of_nonneg_right hnhi hF
    have h₃ : (0 : ℤ) ≤ S := (scaleAt_pos_int bits).le
    norm_num at h₁ h₂ hS
    constructor <;> linarith
  have hguard : -scaleAt bits ≤
      2 * ((exact 1 bits).add (⟨(↑2 ^ d : ℤ) * (↑rem * F), ↑2 ^ d * (↑rem * F)⟩ :
        DyadicBounds bits).neg).lo ∧
      2 * ((exact 1 bits).add (⟨(↑2 ^ d : ℤ) * (↑rem * F), ↑2 ^ d * (↑rem * F)⟩ :
        DyadicBounds bits).neg).hi ≤ scaleAt bits := by
    simpa [S, n, exact, add, neg, sub_eq_add_neg, mul_assoc] using guard
  dsimp only
  simp only [Nat.cast_ofNat]
  rw [ite_eq_left hguard]
  rfl

/-- Weight bounds at the initial step. At the stated precision the
default case is unreachable, as proved by initialWeightBox_sound. -/
def initialWeightBox {pairs depth : ℕ+} (bits terms : ℕ) (seed : UInt32)
    (i : Paired.Coordinate pairs depth) : DyadicBounds bits :=
  (initialWeightBounds bits terms seed i).getD (.exact 0 bits)

theorem initialWeightBox_sound {pairs depth : ℕ+} {bits terms : ℕ} (hbits : 24 ≤ bits)
    (seed : UInt32) (i : Paired.Coordinate pairs depth) :
    (initialWeightBox bits terms seed i).Holds (Paired.initialWeights pairs depth seed i) := by
  have hprecise : 24 ≤ bits + initialWeightGuardBits := by omega
  have hr := radiusBounds_total (bits + initialWeightGuardBits) (terms + initialWeightGuardBits) _ hprecise
    (initialUniformHighBits_lt (Reference.weightSeed seed) (2 * (Paired.coordinateOffset i / 2)))
  let radius := seededRadiusBounds (bits + initialWeightGuardBits) (terms + initialWeightGuardBits)
    seed (Paired.coordinateOffset i)
  change radius.isSome = true at hr
  cases h : initialWeightBounds bits terms seed i with
  | none =>
    rw [initialWeightBounds_eq_trim] at h
    unfold seededNormalBounds seededNormalPairBounds seededNormalPairBoundsWithConstants at h
    cases he : radius with
    | none => simp [he] at hr
    | some r =>
      dsimp only [radius] at he
      simp [he] at h
  | some b =>
    simpa only [initialWeightBox, h, Option.getD_some] using initialWeightBounds_sound h

theorem initial_run_bounds {cfg : RunConfig} {s : RunState cfg} {bits terms : ℕ}
    (hbits : 24 ≤ bits) (hr : run cfg 0 = some s) (i : Paired.Coordinate cfg.pairs cfg.depth) :
    (initialWeightBox bits terms cfg.trainingSeed i).Holds (s.weights i) := by
  unfold run initial at hr
  cases hSplit : Reference.splitOrder cfg.splitSeed with
  | none => simp [hSplit] at hr
  | some table =>
    cases hSampler : Reference.firstShuffle cfg.trainingSize.rows
        (cfg.trainingSeed.toNat ^^^ 0x6261746368657303) with
    | none => simp [hSplit, hSampler] at hr
    | some sampler =>
      simp [hSplit, hSampler] at hr
      subst s
      exact initialWeightBox_sound hbits cfg.trainingSeed i

example (s : RunState (w12x8 11)) (h : run (w12x8 11) 0 = some s)
    (i : Paired.Coordinate 6 8) : (initialWeightBox 192 208 11 i).Holds (s.weights i) :=
  initial_run_bounds (by decide) h i

set_option maxRecDepth 4096 in
/-- A closed integer calculation for one coordinate of the seed-11 box. -/
example :
    let b := initialWeightBox 192 208 11 (.inl (0, (0, 0)) : Paired.Coordinate 6 8)
    b.hi - b.lo ≤ 2 ^ 32 := by decide +kernel

end Transformer.Rotate90.CapriMini
