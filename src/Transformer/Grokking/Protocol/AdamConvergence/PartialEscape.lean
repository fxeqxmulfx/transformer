module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# An undecayed coordinate can pass every bound

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update without decay.
`partialAdamW_converges` has two alternatives: an undecayed coordinate reaches the bound, or the run
converges. For a general analytic loss the first one happens. Take the loss `x₀` on one undecayed
coordinate. Its gradient is `1` everywhere (`gradient_first_coordinate`), so the corrected moments
are exactly `1` and every direction is `1 / (1 + ε)` (`partialAdamDirection_one`). After the warmup
the coordinate falls by `rate / (1 + ε)` at every update, and so passes every bound, for every
positive learning rate (`exists_le_abs_partialAdamRun`).

So convergence of a run that leaves some coordinates undecayed needs a property of the loss that
keeps these coordinates bounded.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} {hyper : Hyper}

/-- **With the gradient `1` the moments are exact**: every direction is `1 / (1 + ε)`. -/
theorem partialAdamDirection_one (beta1_nonneg : 0 ≤ hyper.beta1) (beta1_lt : hyper.beta1 < 1)
    (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1) (decays : ι → Bool)
    (start : ι → ℝ) (step : ℕ) (coordinate : ι) :
    partialAdamDirection hyper decays (fun _ _ => 1) start (step + 1) coordinate =
      1 / (1 + hyper.eps) := by
  have first_eq : ∀ count, (partialAdamRun hyper decays (fun _ _ => 1) start count).first
      coordinate = 1 - hyper.beta1 ^ count := fun count => by
    induction count with
    | zero => simp [partialAdamRun]
    | succ count previous =>
      simp only [partialAdamRun, partialAdamStep, adamStep, previous]
      ring
  have second_eq : ∀ count, (partialAdamRun hyper decays (fun _ _ => 1) start count).second
      coordinate = 1 - hyper.beta2 ^ count := fun count => by
    induction count with
    | zero => simp [partialAdamRun]
    | succ count previous =>
      simp only [partialAdamRun, partialAdamStep, adamStep, previous]
      ring
  have weight1 := one_sub_pow_pos beta1_nonneg beta1_lt (Nat.succ_pos step)
  have weight2 := Real.sqrt_pos.2 (one_sub_pow_pos beta2_nonneg beta2_lt (Nat.succ_pos step))
  rw [partialAdamDirection, first_eq, second_eq, div_self weight1.ne', div_self weight2.ne']

/-- The gradient of the first coordinate is `1`. -/
lemma gradient_first_coordinate (point : EuclideanSpace ℝ (Fin 1)) (coordinate : Fin 1) :
    gradient (fun nearby : EuclideanSpace ℝ (Fin 1) => nearby 0) point coordinate = 1 := by
  have derivative : HasGradientAt (fun nearby : EuclideanSpace ℝ (Fin 1) => nearby 0)
      (EuclideanSpace.single 0 1) point := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine (EuclideanSpace.proj 0 : EuclideanSpace ℝ (Fin 1) →L[ℝ] ℝ).hasFDerivAt.congr_fderiv ?_
    ext direction
    simp [EuclideanSpace.inner_single_left]
  rw [derivative.gradient, Subsingleton.elim coordinate 0]
  simp

/-- **An undecayed coordinate can pass every bound**, for every positive learning rate: on the loss
`x₀` of one undecayed coordinate the first alternative of `partialAdamW_converges` holds for every
bound. -/
theorem exists_le_abs_partialAdamRun (rate_pos : 0 < hyper.rate) (beta1_nonneg : 0 ≤ hyper.beta1)
    (beta1_lt : hyper.beta1 < 1) (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1)
    (eps_pos : 0 < hyper.eps) (start : Fin 1 → ℝ) (bound : ℝ) :
    ∃ step, bound ≤ |(partialAdamRun hyper (fun _ => false)
      (dampedField (fun point => point 0) fun _ _ => 1) start step).params 0| := by
  have field_eq : dampedField (fun point : EuclideanSpace ℝ (Fin 1) => point 0) (fun _ _ => 1) =
      fun _ _ => 1 := by
    funext point coordinate
    rw [dampedField, gradient_first_coordinate, one_mul]
  rw [field_eq]
  set path := partialAdamPath hyper (fun _ : Fin 1 => false) (fun _ _ => 1) start with path_def
  set fall := hyper.rate * (1 / (1 + hyper.eps)) with fall_def
  have fall_pos : 0 < fall := by positivity
  have line : ∀ count, path (hyper.warmup + 1 + count) 0 =
      path (hyper.warmup + 1) 0 - count * fall := fun count => by
    induction count with
    | zero => simp
    | succ count previous =>
      rw [← add_assoc, path_def, partialAdamPath_succ_apply, ← path_def, previous,
        partialAdamDirection_one beta1_nonneg beta1_lt beta2_nonneg beta2_lt,
        Hyper.rateAt_of_lt (by omega)]
      simp only [coordinateDecay, Bool.false_eq_true, ite_false, zero_mul, zero_add]
      push_cast
      ring
  obtain ⟨count, enough⟩ := exists_nat_ge ((bound + path (hyper.warmup + 1) 0) / fall)
  rw [div_le_iff₀ fall_pos] at enough
  refine ⟨hyper.warmup + 1 + count, le_trans ?_ (neg_le_abs _)⟩
  change bound ≤ -path (hyper.warmup + 1 + count) 0
  rw [line]
  linarith

/-! The witness: the source's AdamW constants, whose decay does not act on the coordinate. -/

example := partialAdamDirection_one (hyper := Hyper.source 1) (by norm_num [Hyper.source])
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (by norm_num [Hyper.source])
  (fun index : Fin 2 => index = 0) 0 3 1

example := exists_le_abs_partialAdamRun (hyper := Hyper.source 1) (by norm_num [Hyper.source])
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (by norm_num [Hyper.source])
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) 0 100

end Transformer.Grokking.Protocol.AdamConvergence
