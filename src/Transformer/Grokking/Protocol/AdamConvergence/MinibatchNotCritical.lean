module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPair

/-!
# A minibatch run of AdamW that converges to a point that is not critical

Source: `partialAdamW_converges`, target T7, whose limit solves `decay · x = -(g / (|g| + ε))` for
the gradient `g` of the full batch; `review/flat_spectrum.md`, item WD13.

One real parameter `x` and two samples with the linear losses `x` and `8 x` (`linearLoss`), in turn,
with `β₁ = 1/2`, `β₂ = 5/16` and `ε = 2/7`. The moments that repeat are

* after the first sample `(1 + 8/2) / (3/2) = 10/3` and `(1 + 64 · 5/16) / (21/16) = 16`, with the
  direction `(10/3) / (4 + 2/7) = 7/9`;
* after the second `(8 + 1/2) / (3/2) = 17/3` and `(64 + 5/16) / (21/16) = 49`, with the direction
  `(17/3) / (7 + 2/7) = 7/9`.

The two directions agree, so the run at a constant rate with `0 < rate · decay ≤ 1` converges, from
every start, to `x = -7 / (9 decay)` (`tendsto_adamRun_linearFields`). The full batch has the
gradient `9/2`, and its equation has the only solution `x = -63 / (67 decay)`. So a minibatch run at
a constant rate can converge to a point that does not solve the equation of the full batch, where
the two batches have the gradients `1` and `8` (`limit_not_critical`). By `MinibatchPair` this needs
`β₂ < β₁`.

The convergence is a general fact (`tendsto_of_equal_directions`): if the gradients seen in a
coordinate repeat with a period and all phases have one direction `d`, the coordinate converges to
`-d / decay`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

/-- A sequence converges if it does along every phase of a period, to one limit. -/
lemma tendsto_of_phases {period : ℕ} (period_pos : 0 < period) {value : ℕ → ℝ} {limit : ℝ}
    (phases : ∀ phase, Tendsto (fun cycle => value (cycle * period + phase)) atTop (𝓝 limit)) :
    Tendsto value atTop (𝓝 limit) := by
  intro near member
  have late : ∀ᶠ cycle in atTop, ∀ phase ∈ Finset.range period,
      value (cycle * period + phase) ∈ near :=
    (Filter.eventually_all_finset _).2 fun phase _ => phases phase member
  change ∀ᶠ step in atTop, value step ∈ near
  filter_upwards [(Nat.tendsto_div_const_atTop period_pos.ne').eventually late] with step inside
  have here := inside (step % period) (Finset.mem_range.2 (Nat.mod_lt step period_pos))
  rwa [Nat.div_add_mod'] at here

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps rate direction : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {coordinate : ι} {period : ℕ}

/-- **If the gradients seen in a coordinate repeat with a period and every phase has the same
direction, the coordinate converges**, to `-direction / decays i`. -/
theorem tendsto_of_equal_directions (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path)
    (constant : ∀ᶠ update in atTop, rates update = rate) (moves : 0 < rate * decays coordinate)
    (legal : rate * decays coordinate ≤ 1) (period_pos : 0 < period)
    (cyclic : Function.Periodic (seenGradient fields path coordinate) period)
    (equal : ∀ phase, periodicDirection beta1 beta2 eps period
      (seenGradient fields path coordinate) phase = direction) :
    Tendsto (fun step => path step coordinate) atTop (𝓝 (-direction / decays coordinate)) := by
  have decay_ne : decays coordinate ≠ 0 := (mul_ne_zero_iff.1 moves.ne').2
  let seen := seenGradient fields path coordinate
  have directions : Tendsto (fun step => historyDirection beta1 beta2 eps seen (step + 1)) atTop
      (𝓝 direction) := tendsto_of_phases period_pos fun phase => by
    have limit := direction_tendsto_phase beta1 beta2 eps period 0 0 (fun step => step + 1)
      seen seen
      period_pos ⟨beta1_nonneg, beta1_lt⟩ ⟨beta2_nonneg, beta2_lt⟩ eps_pos (tendsto_add_atTop_nat 1)
      cyclic (by simp only [sub_self]; exact tendsto_const_nhds)
      (by simp only [sub_self]; exact tendsto_const_nhds) phase
    rw [equal] at limit
    exact limit
  obtain ⟨late, steady⟩ := eventually_atTop.1 constant
  refine (tendsto_add_atTop_iff_nat late).1 (tendsto_movingAverage
    (β := 1 - rate * decays coordinate) (sub_nonneg.2 legal) (sub_lt_self 1 moves) (fun step => ?_)
    (((tendsto_add_atTop_iff_nat late).2 directions).neg.div_const (decays coordinate)))
  rw [Nat.add_right_comm, run (step + late) coordinate, steady _ (by omega)]
  field_simp
  ring

/-- The loss `slope · x` of one parameter. -/
noncomputable def linearLoss (slope : ℝ) (point : EuclideanSpace ℝ Unit) : ℝ := point () * slope

/-- The linear loss is analytic. -/
lemma analyticAt_linearLoss (slope : ℝ) (point : EuclideanSpace ℝ Unit) :
    AnalyticAt ℝ (linearLoss slope) point :=
  ((EuclideanSpace.proj () : EuclideanSpace ℝ Unit →L[ℝ] ℝ).analyticAt point).mul analyticAt_const

/-- Its gradient is the slope. -/
lemma lossField_linearLoss (slope : ℝ) (point : Unit → ℝ) (coordinate : Unit) :
    lossField (linearLoss slope) point coordinate = slope := by
  have value : HasGradientAt (linearLoss slope) (WithLp.toLp 2 fun _ : Unit => slope)
      (WithLp.toLp 2 point) := by
    rw [hasGradientAt_iff_hasFDerivAt]
    refine (((EuclideanSpace.proj () : EuclideanSpace ℝ Unit →L[ℝ] ℝ).hasFDerivAt
      (x := WithLp.toLp 2 point)).mul_const slope).congr_fderiv ?_
    ext direction
    simp [PiLp.inner_apply, mul_comm]
  rw [lossField, value.gradient]

/-- The two samples in turn: an odd update sees the loss `x`, an even one `8 x`. -/
noncomputable def linearFields (update : ℕ) : (Unit → ℝ) → Unit → ℝ :=
  lossField (linearLoss (if Even update then 8 else 1))

/-- The directions of a cycle repeat with it. -/
lemma periodicDirection_periodic (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (period_pos : 0 < period) {slopes : ℕ → ℝ}
    (cyclic : Function.Periodic slopes period) :
    Function.Periodic (periodicDirection beta1 beta2 eps period slopes) period := fun phase => by
  have first := periodicMoment_periodic beta1 period slopes period_pos beta1_nonneg beta1_lt cyclic
  have second := periodicMoment_periodic beta2 period (fun past => slopes past ^ 2) period_pos
    beta2_nonneg beta2_lt fun past => congrArg (fun slope : ℝ => slope ^ 2) (cyclic past)
  rw [periodicDirection, Nat.add_right_comm, first, second, periodicDirection]

/-- The slopes `1` and `8` in turn have the direction `7/9` at both phases. -/
lemma periodicDirection_one_eight {slopes : ℕ → ℝ}
    (values : ∀ past, slopes past = if Even (past + 1) then 8 else 1) (phase : ℕ) :
    periodicDirection (1 / 2) (5 / 16) (2 / 7) 2 slopes phase = 7 / 9 := by
  have halves : (0 : ℝ) ≤ 1 / 2 ∧ (1 / 2 : ℝ) < 1 ∧ (0 : ℝ) ≤ 5 / 16 ∧ (5 / 16 : ℝ) < 1 := by
    norm_num
  have cyclic : Function.Periodic slopes 2 := fun past => by
    rw [values, values, Nat.add_right_comm past 2 1]
    simp only [Nat.even_add, even_two, iff_true]
  have root4 : √(16 : ℝ) = 4 := by
    rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have root7 : √(49 : ℝ) = 7 := by
    rw [show (49 : ℝ) = 7 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [← (periodicDirection_periodic halves.1 halves.2.1 halves.2.2.1 halves.2.2.2 two_pos
    cyclic).map_mod_nat]
  have before := Nat.mod_lt phase two_pos
  interval_cases phase % 2
  · rw [periodicDirection, zero_add, periodicMoment_two_one halves.1 halves.2.1,
      periodicMoment_two_one halves.2.2.1 halves.2.2.2, values, values]
    norm_num [root4]
  · rw [periodicDirection, periodicMoment_two_two halves.1 halves.2.1,
      periodicMoment_two_two halves.2.2.1 halves.2.2.2, values, values]
    norm_num [root7]

/-- **The minibatch run converges**, from every start, for every decay `> 0`, every warmup and
every constant rate with `0 < rate · decay ≤ 1`, to `-7 / (9 decay)`. -/
theorem tendsto_adamRun_linearFields {rate decay : ℝ} (moves : 0 < rate * decay)
    (legal : rate * decay ≤ 1) (warmup : ℕ) (start : Unit → ℝ) :
    Tendsto (fun step => (adamRun ⟨rate, warmup, 1 / 2, 5 / 16, 2 / 7, decay⟩ linearFields start
      step).params) atTop (𝓝 fun _ => -(7 / 9) / decay) := by
  let hyper : Hyper := ⟨rate, warmup, 1 / 2, 5 / 16, 2 / 7, decay⟩
  have run := isMinibatchPath_adamRun (hyper := hyper) (by norm_num [hyper]) (by norm_num [hyper])
    linearFields start
  have values : ∀ past, seenGradient linearFields
      (fun step => (adamRun hyper linearFields start step).params) () past =
        if Even (past + 1) then 8 else 1 := fun past => by
    simp only [seenGradient, linearFields, lossField_linearLoss]
  have cyclic : Function.Periodic (seenGradient linearFields
      (fun step => (adamRun hyper linearFields start step).params) ()) 2 := fun past => by
    rw [values, values, Nat.add_right_comm past 2 1]
    simp only [Nat.even_add, even_two, iff_true]
  refine tendsto_pi_nhds.2 fun _ => tendsto_of_equal_directions (rate := rate) (by norm_num [hyper])
    (by norm_num [hyper]) (by norm_num [hyper]) (by norm_num [hyper]) (by norm_num [hyper]) run ?_
    moves legal two_pos cyclic (periodicDirection_one_eight values)
  exact (eventually_gt_atTop (warmup + 1)).mono fun update late =>
    Hyper.rateAt_of_lt (h := hyper) (by simp only [hyper]; omega)

/-- **Its limit is not critical**: the mean of the two losses has the gradient `9/2`, and
`-7 / (9 decay)` does not solve the limit equation of AdamW on the full batch. -/
theorem limit_not_critical {decay : ℝ} (decay_ne : decay ≠ 0) :
    (∀ point : EuclideanSpace ℝ Unit,
      (linearLoss 1 point + linearLoss 8 point) / 2 = linearLoss (9 / 2) point) ∧
    decay * (-(7 / 9) / decay) ≠ -(lossField (linearLoss (9 / 2)) (fun _ => -(7 / 9) / decay) () /
      (|lossField (linearLoss (9 / 2)) (fun _ => -(7 / 9) / decay) ()| + 2 / 7)) := by
  refine ⟨fun point => by simp only [linearLoss]; ring, ?_⟩
  rw [lossField_linearLoss, mul_div_cancel₀ _ decay_ne, abs_of_pos (by norm_num)]
  norm_num

/-! The witnesses: Capri-Milli's rate `0.003` and decay `0.01`, and the constant sequence `1`. -/

example := tendsto_of_equal_directions (coordinate := ()) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (direction := 0) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (isMinibatchPath_zero (fun _ => 1) (fun _ => 1) _ _ _) (rate := 1)
  (Eventually.of_forall fun _ => rfl)
  (by norm_num) (by norm_num) (period := 1) one_pos (fun _ => rfl) fun _ => by
    have seen : seenGradient (fun _ _ => 0) (fun _ => 0) () = fun _ => 0 := rfl
    simp [periodicDirection, periodicMoment, moment_constant, seen]

example := periodicDirection_periodic (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (period := 2) two_pos
  (slopes := fun _ => 3) fun _ => rfl

example (phase : ℕ) := periodicDirection_one_eight (slopes := fun past =>
  if Even (past + 1) then 8 else 1) (fun _ => rfl) phase

example := tendsto_of_phases (period := 2) two_pos (value := fun _ => 1) fun _ => tendsto_const_nhds

example (start : Unit → ℝ) := tendsto_adamRun_linearFields (rate := 3 / 1000) (decay := 1 / 100)
  (by norm_num) (by norm_num) 1000 start

example := limit_not_critical (decay := 1 / 100) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
