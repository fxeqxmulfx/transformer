module

public import Transformer.TwoBases.SelfFound.EndsNetwork

/-!
# What the units of a layer hold, up to a share

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `HoldsWaves`: the second layer has one unit for each of some additive waves, up to a share of the
  unit, and no weights in any other unit.
* `HoldsLines`: the same for the first layer and some functions of the denominator.
* `HoldsWaves.ncard_living`, `HoldsLines.ncard_living`: for a share below `1` these units do have
  weights, so their number is that of the waves or functions.
* `eventually_near_waves`, `eventually_near_lines`: near a `sharedNetwork` the units hold its waves
  and its lines.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {waves : Finset (ZMod 97)ˣ}

/-- The two functions of a unit of the second layer are multiples of the wave `x ↦ ψ (r * x)` and of
its conjugate, up to the share `tolerance` of these multiples. -/
def HoldsWave (tolerance : ℝ) (weights : AllWeights k l) (u : l) (r : (ZMod 97)ˣ) : Prop :=
  (∃ scale ≠ 0, ∀ c, ‖summands weights u c - scale * waveAt r c‖ ≤ tolerance * ‖scale‖) ∧
    ∃ scale ≠ 0, ∀ q, ‖outs weights u q - scale * conj (waveAt r q)‖ ≤ tolerance * ‖scale‖

/-- **One unit for each of these waves, and no others.** The second layer has a unit of its own for
each wave in `waves`, and all other units of this layer have no weights. -/
def HoldsWaves (tolerance : ℝ) (waves : Finset (ZMod 97)ˣ) (weights : AllWeights k l) : Prop :=
  ∃ reader : waves ↪ l, (∀ r, HoldsWave tolerance weights (reader r) r) ∧
    ∀ u ∉ Set.range reader, ∀ index, weights (.inr (u, index)) = 0

/-- **One unit for each of these functions of the denominator, and no others.** The first layer has
a unit of its own for each `line i`, whose function of the denominator is a multiple of it up to the
share `tolerance` of this multiple. All other units of this layer have no weights. -/
def HoldsLines {I : Type*} (tolerance : ℝ) (line : I → (ZMod 97)ˣ → ℂ) (weights : AllWeights k l) :
    Prop :=
  ∃ holder : I ↪ k, (∀ i, ∃ scale ≠ 0, ∀ b,
      ‖denominators weights (holder i) b - scale * line i b‖ ≤ tolerance * ‖scale‖) ∧
    ∀ j ∉ Set.range holder, ∀ index, weights (.inl (j, index)) = 0

lemma HoldsWaves.mono {small large : ℝ} (le : small ≤ large) {weights : AllWeights k l}
    (holds : HoldsWaves small waves weights) : HoldsWaves large waves weights := by
  obtain ⟨reader, near, idle⟩ := holds
  refine ⟨reader, fun r => ?_, idle⟩
  obtain ⟨⟨first, first_ne, summand⟩, second, second_ne, out⟩ := near r
  exact ⟨⟨first, first_ne, fun c => (summand c).trans
    (mul_le_mul_of_nonneg_right le (norm_nonneg first))⟩, second, second_ne, fun q =>
      (out q).trans (mul_le_mul_of_nonneg_right le (norm_nonneg second))⟩

lemma HoldsLines.mono {I : Type*} {small large : ℝ} (le : small ≤ large)
    {line : I → (ZMod 97)ˣ → ℂ} {weights : AllWeights k l}
    (holds : HoldsLines small line weights) : HoldsLines large line weights := by
  obtain ⟨holder, near, idle⟩ := holds
  refine ⟨holder, fun i => ?_, idle⟩
  obtain ⟨scale, scale_ne, values⟩ := near i
  exact ⟨scale, scale_ne, fun b => (values b).trans
    (mul_le_mul_of_nonneg_right le (norm_nonneg scale))⟩

/-- A value of modulus at least `1`, met up to a share below `1`, is not zero. -/
lemma ne_zero_of_near {tolerance : ℝ} (small : tolerance < 1) {value scale target : ℂ}
    (scale_ne : scale ≠ 0) (large : 1 ≤ ‖target‖)
    (near : ‖value - scale * target‖ ≤ tolerance * ‖scale‖) : value ≠ 0 := fun zero => by
  rw [zero, zero_sub, norm_neg, norm_mul] at near
  have := norm_pos_iff.mpr scale_ne
  nlinarith

/-- As many units of the second layer have weights as there are waves. -/
lemma HoldsWaves.ncard_living {tolerance : ℝ} (small : tolerance < 1) {weights : AllWeights k l}
    (holds : HoldsWaves tolerance waves weights) :
    {u : l | ∃ index, weights (.inr (u, index)) ≠ 0}.ncard = waves.card := by
  obtain ⟨reader, near, idle⟩ := holds
  have living : {u : l | ∃ index, weights (.inr (u, index)) ≠ 0} = Set.range reader := by
    ext u
    refine ⟨fun ⟨index, nonzero⟩ => by_contra fun outside => nonzero (idle u outside index), ?_⟩
    rintro ⟨r, rfl⟩
    obtain ⟨⟨scale, scale_ne, values⟩, -⟩ := near r
    exact ⟨.inr (.inl 0), ne_zero_of_near small scale_ne (AddChar.norm_apply _ _).ge (values 0)⟩
  rw [living, ← Set.image_univ, Set.ncard_image_of_injective _ reader.injective, Set.ncard_univ,
    Nat.card_eq_fintype_card, Fintype.card_coe]

/-- As many units of the first layer have weights as there are functions, if each has a value of
modulus at least `1`. -/
lemma HoldsLines.ncard_living {I : Type*} {tolerance : ℝ} (small : tolerance < 1)
    {line : I → (ZMod 97)ˣ → ℂ} (large : ∀ i, ∃ b, 1 ≤ ‖line i b‖) {weights : AllWeights k l}
    (holds : HoldsLines tolerance line weights) :
    {j : k | ∃ index, weights (.inl (j, index)) ≠ 0}.ncard = Nat.card I := by
  obtain ⟨holder, near, idle⟩ := holds
  have living : {j : k | ∃ index, weights (.inl (j, index)) ≠ 0} = Set.range holder := by
    ext j
    refine ⟨fun ⟨index, nonzero⟩ => by_contra fun outside => nonzero (idle j outside index), ?_⟩
    rintro ⟨i, rfl⟩
    obtain ⟨scale, scale_ne, values⟩ := near i
    obtain ⟨b, some⟩ := large i
    exact ⟨.inr (.inl b), ne_zero_of_near small scale_ne some (values b)⟩
  rw [living, ← Set.image_univ, Set.ncard_image_of_injective _ holder.injective, Set.ncard_univ]

/-- Other names and another size for the functions of the denominator. -/
lemma HoldsLines.change {I J : Type*} (names : J ≃ I) {factor : ℂ} (factor_ne : factor ≠ 0)
    {tolerance : ℝ} {line : I → (ZMod 97)ˣ → ℂ} {other : J → (ZMod 97)ˣ → ℂ}
    (same : ∀ j b, line (names j) b = factor * other j b) {weights : AllWeights k l}
    (holds : HoldsLines (tolerance * ‖factor‖) line weights) :
    HoldsLines tolerance other weights := by
  obtain ⟨holder, near, idle⟩ := holds
  refine ⟨names.toEmbedding.trans holder, fun j => ?_, fun j outside => idle j fun ⟨i, at_i⟩ =>
    outside ⟨names.symm i, by simpa using at_i⟩⟩
  obtain ⟨scale, scale_ne, values⟩ := near (names j)
  refine ⟨scale * factor, mul_ne_zero scale_ne factor_ne, fun b => ?_⟩
  have h := values b
  rw [same, ← mul_assoc] at h
  exact h.trans_eq (by rw [norm_mul]; ring)

variable (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l) (line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ)

/-- A continuous function near its value at a point. -/
lemma eventually_near {X : Type*} [TopologicalSpace X] {function : X → ℂ} {point : X}
    (continuous : Continuous function) {target : ℂ} (value : function point = target) {reach : ℝ}
    (reach_pos : 0 < reach) : ∀ᶠ x in 𝓝 point, ‖function x - target‖ ≤ reach := by
  refine (((continuous.fun_sub continuous_const).norm.tendsto point).eventually_lt_const ?_).mono
    fun _ less => less.le
  rwa [value, sub_self, norm_zero]

variable [Fintype k] [Fintype l] {first second tolerance : ℝ}

/-- **Near the network its readers hold their waves.** -/
lemma eventually_near_waves (second_pos : 0 < second) (tolerance_pos : 0 < tolerance) :
    ∀ᶠ weights in 𝓝 (sharedNetwork place reader line turn first second),
      ∀ r, HoldsWave tolerance weights (reader r) r := by
  have scale_ne : (second : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ ≠ 0 :=
    mul_ne_zero (Complex.ofReal_ne_zero.mpr second_pos.ne') (inv_ne_zero sqrt_ninety_seven_ne)
  have reach_pos := mul_pos tolerance_pos (norm_pos_iff.mpr scale_ne)
  refine eventually_all.mpr fun r => ((eventually_all.mpr fun c => ?_).and
    (eventually_all.mpr fun q => ?_)).mono fun weights near =>
      ⟨⟨_, scale_ne, near.1⟩, ⟨_, scale_ne, near.2⟩⟩
  · exact eventually_near (continuous_weight (.inr (reader r, .inr (.inl c))))
      ((summands_shared place reader line turn first second r c).trans (mul_assoc _ _ _).symm)
        reach_pos
  · exact eventually_near (continuous_weight (.inr (reader r, .inr (.inr q))))
      ((outs_shared place reader line turn first second r q).trans (mul_assoc _ _ _).symm)
        reach_pos

/-- **Near the network the units of the first layer hold its lines.** -/
lemma eventually_near_lines (first_pos : 0 < first) (tolerance_pos : 0 < tolerance) :
    ∀ᶠ weights in 𝓝 (sharedNetwork place reader line turn first second),
      ∀ i, ∃ scale ≠ 0, ∀ b,
        ‖denominators weights (place i) b - scale * line i b‖ ≤ tolerance * ‖scale‖ := by
  have scale_ne : (first : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr first_pos.ne'
  refine eventually_all.mpr fun i => (eventually_all.mpr fun b => eventually_near
    (continuous_weight (.inl (place i, .inr (.inl b))))
      (denominators_shared place reader line turn first second i b)
        (mul_pos tolerance_pos (norm_pos_iff.mpr scale_ne))).mono fun weights near =>
          ⟨_, scale_ne, near⟩

end Transformer.TwoBases.SelfFound
