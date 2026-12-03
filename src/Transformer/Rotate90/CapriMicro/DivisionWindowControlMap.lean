module

public import Transformer.Rotate90.CapriMicro.DivisionControlledOffset

/-!
# A finite linear map for the exact AdamW window controls

Source: `review/flat_spectrum.md`, *A finite feasibility test for controlled AdamW exits*.
Keep the exit scale and the window length fixed. Positive scale increments
and a signed correction along the launch direction parameterize the weight tangent.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- One control for each scale increment and two controls whose
difference is the signed exit correction. -/
abbrev DivisionWindowControl (k : ℕ) := Fin (k + 1) ⊕ Bool

/-- The physical scale sequence. Increments past the end of the window
can be set to one. -/
noncomputable def divisionWindowControlScale (k : ℕ) (a : DivisionWindowControl k → ℝ) (j : ℕ) : ℝ :=
  ∑ n ∈ range (j + 1), if h : n < k + 1 then a (.inl ⟨n, h⟩) else 1

/-- Positive increment coordinates give positive strictly increasing
scales for the actual rate construction. -/
theorem divisionWindowControlScale_pos {k : ℕ} {a : DivisionWindowControl k → ℝ}
    (ha : ∀ j : Fin (k + 1), 0 < a (.inl j)) :
    (∀ j, 0 < divisionWindowControlScale k a j) ∧
      ∀ j, divisionWindowControlScale k a j < divisionWindowControlScale k a (j + 1) :=
  divisionControlledWindow_sum_controls (increment := fun n =>
    if h : n < k + 1 then a (.inl ⟨n, h⟩) else 1) (fun n => by split_ifs; exacts [ha _, zero_lt_one])

/-- The linear scale sum on the finite domain. Values beyond the exit
index do not enter the tangent. -/
noncomputable def divisionWindowControlScaleMap (k j : ℕ) :
    (DivisionWindowControl k → ℝ) →ₗ[ℝ] ℝ :=
  ∑ n ∈ range (j + 1), if h : n < k + 1 then LinearMap.proj (.inl ⟨n, h⟩) else 0

theorem divisionWindowControlScaleMap_apply (k j : ℕ) (hj : j ≤ k) (a : DivisionWindowControl k → ℝ) :
    divisionWindowControlScaleMap k j a = divisionWindowControlScale k a j := by
  rw [divisionWindowControlScaleMap, LinearMap.sum_apply, divisionWindowControlScale]
  apply sum_congr rfl
  intro n hn
  have h : n < k + 1 := by have := mem_range.mp hn; omega
  simp only [dite_eq_left h, LinearMap.proj_apply]

/-- The exact tangent at a fixed exit scale, expressed as a linear
map of the positive increments and the two signed correction coordinates. -/
noncomputable def divisionWindowControlTangentMap
    (s base : DivisionAdamWState) (anchor k : ℕ) (batch : ℕ → List (Fin 9312)) (κ : ℝ) :
    (DivisionWindowControl k → ℝ) →ₗ[ℝ] Weights 8 16 4 :=
  let A := divisionWindowControlScaleMap k
  let B : (DivisionWindowControl k → ℝ) →ₗ[ℝ] ℝ := LinearMap.proj (.inr true) - LinearMap.proj (.inr false)
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let d := divisionControlledDirectionLimit base anchor
  LinearMap.pi fun i =>
    let limit := divisionControlledExitLimitBuffer (base.optimizer i) (anchor + 1 + k + 1) k
    let G j := 10 * (9 / 10 : ℝ) ^ (k - j) * divisionBatchGradient 0 v (batch j) i /
      divisionMomentDivisor limit
    (∑ j ∈ range (k + 1), G j • A j) +
      κ • ((-s.weights i) • A 0 + ∑ j ∈ range k, (100 * d j i) • (A (j + 1) - A j)) +
      v i • B - (100 * κ * d k i) • A k

/-- Every finite control vector gives exactly the native weight tangent
for its physical scales and signed correction. -/
theorem divisionWindowControlTangentMap_apply
    (s base : DivisionAdamWState) (anchor k : ℕ) (batch : ℕ → List (Fin 9312)) (κ : ℝ)
    (a : DivisionWindowControl k → ℝ) :
    divisionWindowControlTangentMap s base anchor k batch κ a =
      divisionControlledOffsetVelocity s base anchor k (divisionWindowControlScale k a) batch κ
        (a (.inr true) - a (.inr false)) := by
  let A := divisionWindowControlScaleMap k
  let amp := divisionWindowControlScale k a
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let d := divisionControlledDirectionLimit base anchor
  funext i
  let D := divisionMomentDivisor (divisionControlledExitLimitBuffer (base.optimizer i) (anchor + 1 + k + 1) k)
  let g := fun j => divisionBatchGradient 0 v (batch j) i
  let response j : Weights 8 16 4 := fun q => -amp j * divisionBatchGradient 0 v (batch j) q
  simp only [divisionWindowControlTangentMap, LinearMap.pi_apply, LinearMap.add_apply, LinearMap.sub_apply,
    LinearMap.smul_apply, smul_eq_mul, LinearMap.sum_apply, LinearMap.proj_apply,
    divisionControlledOffsetVelocity]
  have hfirst : (∑ j ∈ range (k + 1), (10 * (9 / 10 : ℝ) ^ (k - j) * g j / D) * A j a) =
      -100 * divisionMomentResponse response (k + 1) i / D := by
    rw [divisionMomentResponse_succ_eq_sum, mul_sum, sum_div]
    apply sum_congr rfl
    intro j hj
    have h := divisionWindowControlScaleMap_apply k j (by have := mem_range.mp hj; omega) a
    change A j a = amp j at h
    rw [h]
    dsimp only [response, g]
    ring
  have hdrift : (-s.weights i) * A 0 a + (∑ j ∈ range k, (100 * d j i) * (A (j + 1) a - A j a)) =
      divisionControlledWindowDrift s base anchor amp k i := by
    unfold divisionControlledWindowDrift
    rw [show A 0 a = amp 0 from divisionWindowControlScaleMap_apply k 0 (Nat.zero_le k) a]
    congr 1
    · ring
    · apply sum_congr rfl
      intro j hj
      have hlt := mem_range.mp hj
      rw [show A (j + 1) a = amp (j + 1) from divisionWindowControlScaleMap_apply k (j + 1) hlt a,
        show A j a = amp j from divisionWindowControlScaleMap_apply k j hlt.le a]
      dsimp only [d]
      ring
  change (∑ j ∈ range (k + 1), (10 * (9 / 10 : ℝ) ^ (k - j) * g j / D) * A j a) +
    κ * ((-s.weights i) * A 0 a + (∑ j ∈ range k, (100 * d j i) * (A (j + 1) a - A j a))) +
    v i * (a (.inr true) - a (.inr false)) - (100 * κ * d k i) * A k a =
    -100 * divisionMomentResponse response (k + 1) i / D +
    κ * divisionControlledWindowDrift s base anchor amp k i +
    (a (.inr true) - a (.inr false)) * v i - 100 * κ * amp k * d k i
  rw [hfirst, hdrift, show A k a = amp k from divisionWindowControlScaleMap_apply k k le_rfl a]
  ring

example := divisionWindowControlScale_pos (k := 2) (a := fun _ => 1) (fun _ => zero_lt_one)

end Transformer.Rotate90.CapriMicro
