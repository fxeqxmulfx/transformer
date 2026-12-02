module

public import Transformer.Grokking.FlatSpectrum.Training.NuclearMin
public import Transformer.Grokking.FlatSpectrum.Training.Convergence

/-!
# A run whose gradient field moves

Source: `review/flat_spectrum.md`, item WD4 and *From the joint code to Capri Micro*, stages
1 and 3. In a joint run the factors take a step of `decayStep` with the gradient field of the
loss at the current values of the other parameters, such as an answer code or a backbone.
These parameters move along with the factors. WD4 is stated for a variable matrix
`M_t → M∞`. So if the other parameters converge and the field is continuous at the limit, the
limit of the factors is a decayed minimum of the loss at the limiting parameters
(`isDecayedMin_of_tendsto_of_moving`). Its product minimizes that loss plus `λ ‖·‖_S1`
(`isNuclearMin_of_tendsto_of_moving`). The example holds the field fixed.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology
open scoped ComplexOrder

variable {m n k P : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq m] [DecidableEq n]
  [TopologicalSpace P] {G : P → Matrix m n ℂ → Matrix m n ℂ} {L : Matrix m n ℂ → ℝ}
  {p : ℕ → P} {pinf : P} {W : ℕ → Matrix m k ℂ × Matrix n k ℂ} {U : Matrix m k ℂ}
  {V : Matrix n k ℂ} {η lam : ℝ}

/-- **A convergent run with a moving gradient field ends at a decayed minimum**
(`review/flat_spectrum.md`, items WD4 and WD5). The factors take the step `decayStep` with the
field `G (p t)`. The parameters `p t` converge to `p∞`, the field is continuous at
`(p∞, U Vᴴ)`, and `L` satisfies the first-order inequality with `G p∞`. With a start of full
row rank and positive definite step matrices, the limit `(U, V)` of the factors has the least
weight-decayed loss `L` among the factorizations of every width. -/
theorem isDecayedMin_of_tendsto_of_moving (hconv : ∀ X Y, L X + pairing (G pinf X) (Y - X) ≤ L Y)
    (hG : ContinuousAt (fun x : P × Matrix m n ℂ => G x.1 x.2) (pinf, U * Vᴴ)) (hη : 0 < η)
    (hrec : ∀ t, W (t + 1) = decayStep (G (p t)) η lam (W t))
    (hfull : Function.Surjective (stack (W 0).1 (W 0).2).mulVec)
    (hstep : ∀ t, (1 - η • lift lam (G (p t) ((W t).1 * (W t).2ᴴ))).PosDef)
    (hp : Tendsto p atTop (𝓝 pinf)) (hW : Tendsto W atTop (𝓝 (U, V))) :
    IsDecayedMin L lam U V := by
  have hS : Tendsto (fun t => stack (W t).1 (W t).2) atTop (𝓝 (stack U V)) :=
    (continuous_stack.tendsto (U, V)).comp hW
  have hX : Tendsto (fun t => (p t, (W t).1 * (W t).2ᴴ)) atTop (𝓝 (pinf, U * Vᴴ)) :=
    hp.prodMk_nhds ((continuous_mul_conjTranspose.tendsto (U, V)).comp hW)
  have hM : Tendsto (fun t => lift lam (G (p t) ((W t).1 * (W t).2ᴴ))) atTop
      (𝓝 (lift lam (G pinf (U * Vᴴ)))) :=
    ((continuous_lift lam).tendsto _).comp (hG.tendsto.comp hX)
  have hsucc : ∀ t, stack (W (t + 1)).1 (W (t + 1)).2 =
      (1 - η • lift lam (G (p t) ((W t).1 * (W t).2ᴴ))) * stack (W t).1 (W t).2 := fun t => by
    rw [hrec t]
    exact stack_decayStep (G (p t)) η lam (W t).1 (W t).2
  obtain ⟨B, hB⟩ := exists_frobeniusSq_le_of_tendsto hS
  have hpsd := posSemidef_of_tendsto (lift_isHermitian lam _) hM hη hstep hsucc hfull hB
  have hc : Continuous fun A : Matrix (m ⊕ n) (m ⊕ n) ℂ => 1 - η • A :=
    continuous_const.sub (continuous_id.const_smul η)
  have h1 := eq_mul_of_tendsto_of_succ ((hc.tendsto _).comp hM) hS hsucc
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, eq_comm, sub_eq_self, smul_eq_zero] at h1
  exact isDecayedMin_of_posSemidef hconv (h1.resolve_left hη.ne') hpsd

/-- **The product of a convergent run with a moving field is a nuclear minimum**
(`review/flat_spectrum.md`, items WD4 and WD5): under the hypotheses of
`isDecayedMin_of_tendsto_of_moving` with `λ ≥ 0`, `U Vᴴ` minimizes `L + λ ‖·‖_S1`. -/
theorem isNuclearMin_of_tendsto_of_moving (hconv : ∀ X Y, L X + pairing (G pinf X) (Y - X) ≤ L Y)
    (hG : ContinuousAt (fun x : P × Matrix m n ℂ => G x.1 x.2) (pinf, U * Vᴴ)) (hη : 0 < η)
    (hlam : 0 ≤ lam) (hrec : ∀ t, W (t + 1) = decayStep (G (p t)) η lam (W t))
    (hfull : Function.Surjective (stack (W 0).1 (W 0).2).mulVec)
    (hstep : ∀ t, (1 - η • lift lam (G (p t) ((W t).1 * (W t).2ᴴ))).PosDef)
    (hp : Tendsto p atTop (𝓝 pinf)) (hW : Tendsto W atTop (𝓝 (U, V))) :
    IsNuclearMin L lam (U * Vᴴ) :=
  (isDecayedMin_of_tendsto_of_moving hconv hG hη hrec hfull hstep hp hW).isNuclearMin hlam

/-- The linear loss `L X = −Re X` of a `1 × 1` matrix with a field that ignores the constant
parameter. The run from `U₀ = [1 0]`, `V₀ = [0 1]` with step `¼` converges. -/
example := isNuclearMin_of_tendsto_of_moving (P := Unit) (L := fun X => pairing (-1) X)
  (G := fun _ _ => (-1 : Matrix (Fin 1) (Fin 1) ℂ)) (p := fun _ => ()) (pinf := ())
  (W := decayRun (fun _ => -1) (1 / 4) 1 (fromCols 1 0) (fromCols 0 1)) (η := 1 / 4) (lam := 1)
  (fun X Y => by rw [pairing_sub_right]; exact (add_sub_cancel _ _).le)
  continuous_const.continuousAt (by norm_num) zero_le_one
  (fun t => by rw [decayRun, Function.iterate_succ_apply', ← decayRun])
  (fun v => ⟨v, by simp [decayRun, stack_fromCols_one]⟩)
  (fun _ => one_sub_smul_lift_posDef (g := 1) (by norm_num) zero_le_one
    (by simp [frobeniusSq]) (by norm_num))
  tendsto_const_nhds (tendsto_decayRun_linear (by norm_num) (by norm_num) _ _)

end Transformer.Grokking.FlatSpectrum.Training
