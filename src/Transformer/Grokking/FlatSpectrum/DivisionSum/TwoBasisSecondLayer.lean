module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

/-!
# The second layer of the two-basis model, over any frozen first layer

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), for the model, and
`review/flat_spectrum.md`, *Training reaches the optimal fit* (added), items WD2, WD7, WD8 and
WD10, for the training of one matrix. Here the first layer is any fixed matrix `Z`, trained or
not. With `F` the matrix of its powers, the second layer `M` enters the output only through the
linear map `M ↦ F M`, and its loss and gradient are

    L M = ½ ‖P_Ω (F M - K)‖²,    G M = Fᴴ P_Ω (F M - K),    K = ψ (a / b + c).

What the convergence theorems of `Training.AlmostEvery` ask of a loss is known for the squared loss
on the output and is pulled back through this map.

* `L` is nonnegative (`secondLoss_nonneg`).
* `L` is real-analytic in the entries of `M` (`analyticAt_secondLoss`): a real-analytic function
  after a linear one.
* `G` is continuous (`continuous_secondGradient`).
* `L M + ⟨G M, N - M⟩ ≤ L N` (`secondLoss_first_order`): `Fᴴ` is the adjoint of `M ↦ F M`, so the
  left side is that of the inequality for the squared loss at the outputs `F M` and `F N`.

So for every weight decay `λ > 0`, every level and every width at least `97`, the number of powers
and of summands, small steps from almost every start below the level converge to a factorization of
least weight-decayed loss among those of every width (`exists_rateBound_secondRun`). The product
`M` of such a factorization has `L M + λ ‖M‖_S1 ≤ L N + λ ‖N‖_S1` for every matrix `N`
(`secondLoss_add_nuclearNorm_le`), whether or not some matrix fits the seen questions exactly. No
condition is put on the first layer or on the set of seen questions. The bound on the rate depends
on both, on the weight decay and on the level.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

variable (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) (Ω : Set Question)

/-- The output is linear in the second layer: a difference of second layers gives the difference of
the outputs. -/
lemma output_sub (second other : Matrix (Fin 97) (ZMod 97) ℂ) :
    output first (second - other) = output first second - output first other :=
  Matrix.mul_sub _ _ _

/-- The output is continuous in the second layer. -/
lemma continuous_output : Continuous (output first) :=
  Continuous.matrix_mul continuous_const continuous_id

/-- The loss of the second layer is nonnegative. -/
theorem secondLoss_nonneg (second : Matrix (Fin 97) (ZMod 97) ℂ) :
    0 ≤ secondLoss first Ω second :=
  fitLoss_nonneg Ω answerKernel (output first second)

/-- The loss of the second layer is continuous. -/
theorem continuous_secondLoss : Continuous (secondLoss first Ω) :=
  (continuous_fitLoss Ω answerKernel).comp (continuous_output first)

/-- The gradient of the second layer is continuous. -/
theorem continuous_secondGradient : Continuous (secondGradient first Ω) :=
  Continuous.matrix_mul continuous_const
    ((continuous_mask_sub Ω answerKernel).comp (continuous_output first))

/-- **The loss of the second layer satisfies the first-order inequality** with `secondGradient`
(`review/flat_spectrum.md`, item WD7, through the linear map `M ↦ F M`): as
`⟨Fᴴ R, N - M⟩ = ⟨R, F N - F M⟩`, it is the inequality of the squared loss at the two outputs. -/
theorem secondLoss_first_order (second other : Matrix (Fin 97) (ZMod 97) ℂ) :
    secondLoss first Ω second + pairing (secondGradient first Ω second) (other - second) ≤
      secondLoss first Ω other := by
  have adjoint : pairing (secondGradient first Ω second) (other - second) =
      pairing (mask Ω (output first second - answerKernel))
        (output first other - output first second) := by
    rw [secondGradient, pairing_mul_left, conjTranspose_conjTranspose, ← output_sub]
    rfl
  rw [adjoint]
  exact fitLoss_first_order Ω answerKernel (output first second) (output first other)

/-- The entries of the output as a linear function of the entries of the second layer. -/
noncomputable def outputEntries :
    EuclideanSpace ℂ (Fin 97 × ZMod 97) →ₗ[ℝ] EuclideanSpace ℂ (Pair × ZMod 97) where
  toFun entries := WithLp.toLp 2 fun cell =>
    output first (Matrix.of fun power summand => entries (power, summand)) cell.1 cell.2
  map_add' entries others := by
    ext cell
    simp [output, Matrix.mul_apply, mul_add, Finset.sum_add_distrib]
  map_smul' scalar entries := by
    ext cell
    simp [output, Matrix.mul_apply, Finset.mul_sum, mul_left_comm]

/-- **The loss of the second layer is real-analytic in its entries** (`review/flat_spectrum.md`,
item WD8, through the linear map `M ↦ F M`): the squared loss is real-analytic in the entries of the
output, and these are linear in the entries of the second layer. -/
theorem analyticAt_secondLoss (point : EuclideanSpace ℂ (Fin 97 × ZMod 97)) :
    AnalyticAt ℝ (fun entries : EuclideanSpace ℂ (Fin 97 × ZMod 97) =>
      secondLoss first Ω (Matrix.of fun power summand => entries (power, summand))) point :=
  (analyticAt_fitLoss Ω answerKernel (outputEntries first point)).comp
    ((outputEntries first).toContinuousLinearMap.analyticAt point)

/-- **The second layer converges over any frozen first layer** (`review/flat_spectrum.md`, item
WD10): for every first layer, every set of seen questions, every weight decay `λ > 0`, every level
and every width at least `97` there is a bound on the rate such that for every rate below it and
almost every start of weight-decayed loss at most the level, gradient descent with weight decay on
the factors of the second layer converges, to a factorization of least weight-decayed loss among
those of every width. -/
theorem exists_rateBound_secondRun {l : Type*} [Fintype l] (width : 97 ≤ Fintype.card l)
    {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : EuclideanSpace ℂ ((Fin 97 ⊕ ZMod 97) × l),
        flatLoss (secondLoss first Ω) decay start ≤ level →
          ∃ (U : Matrix (Fin 97) l ℂ) (V : Matrix (ZMod 97) l ℂ),
            Tendsto (decayRun (secondGradient first Ω) rate decay (factors start).1
              (factors start).2) atTop (𝓝 (U, V)) ∧
            IsDecayedMin (secondLoss first Ω) decay U V :=
  exists_pos_ae_tendsto_decayRun_isDecayedMin (secondLoss_first_order first Ω)
    (continuous_secondGradient first Ω) (analyticAt_secondLoss first Ω) decay_pos
    (secondLoss_nonneg first Ω) level (Or.inl (by rwa [Fintype.card_fin]))

/-- Width `97` over the first layer `χ (a / b)`, with 192 pairs seen: the hypotheses hold at the
weight decay `1` and the level `1`. -/
example (χ : MulChar (ZMod 97) ℂ) := exists_rateBound_secondRun (l := Fin 97)
  (Matrix.of fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) =>
    χ (numerator / (denominator : ZMod 97))) fewPairs (Fintype.card_fin 97).ge one_pos 1

/-- **Second layers of least weight-decayed loss exist at every width at least `97`**
(`review/flat_spectrum.md`, item WD10), over any first layer. -/
theorem exists_isDecayedMin_secondLoss {l : Type*} [Fintype l] (width : 97 ≤ Fintype.card l)
    {decay : ℝ} (decay_pos : 0 < decay) :
    ∃ (U : Matrix (Fin 97) l ℂ) (V : Matrix (ZMod 97) l ℂ),
      IsDecayedMin (secondLoss first Ω) decay U V :=
  exists_isDecayedMin_of_card_le (secondLoss_first_order first Ω)
    (continuous_secondGradient first Ω) (analyticAt_secondLoss first Ω) decay_pos
    (secondLoss_nonneg first Ω) (Or.inl (by rwa [Fintype.card_fin]))

example := exists_isDecayedMin_secondLoss (l := Fin 97) 0 fewPairs (Fintype.card_fin 97).ge one_pos

variable {first Ω}

/-- **A trained second layer against any other** (`review/flat_spectrum.md`, item WD2): the product
`M = U Vᴴ` of a factorization of least weight-decayed loss has
`L M + λ ‖M‖_S1 ≤ L N + λ ‖N‖_S1` for every matrix `N`. -/
theorem secondLoss_add_nuclearNorm_le {l : Type*} [Fintype l] {decay : ℝ}
    (decay_nonneg : 0 ≤ decay) {U : Matrix (Fin 97) l ℂ} {V : Matrix (ZMod 97) l ℂ}
    (minimum : IsDecayedMin (secondLoss first Ω) decay U V) (other : Matrix (Fin 97) (ZMod 97) ℂ) :
    secondLoss first Ω (U * Vᴴ) + decay * nuclearNorm (U * Vᴴ) ≤
      secondLoss first Ω other + decay * nuclearNorm other :=
  minimum.add_nuclearNorm_le decay_nonneg other

/-- The hypotheses hold at some factorization of width `97`, over any first layer. -/
example (first : Matrix (ZMod 97) (ZMod 97)ˣ ℂ) (Ω : Set Question) :
    ∃ (U : Matrix (Fin 97) (Fin 97) ℂ) (V : Matrix (ZMod 97) (Fin 97) ℂ), ∀ other,
      secondLoss first Ω (U * Vᴴ) + 1 * nuclearNorm (U * Vᴴ) ≤
        secondLoss first Ω other + 1 * nuclearNorm other :=
  (exists_isDecayedMin_secondLoss first Ω (Fintype.card_fin 97).ge one_pos).imp fun _ =>
    Exists.imp fun _ minimum => secondLoss_add_nuclearNorm_le zero_le_one minimum

end Transformer.Grokking.FlatSpectrum.DivisionSum
