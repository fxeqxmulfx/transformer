module

public import Transformer.CapriMilli.Wide.JointUnevenRun

/-!
# One hidden pair ends the trap of the zero weights

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding`: the ten seeds of
`experiments/capri_milli_convergence/task.md` never see the triples of `500` pairs `(a / b, c)`.
The theorems are not in the source; real arithmetic, every update on all seen triples.

`besides hidden` is the full table without the triples of some hidden pairs. If the pair `(0, c)`
is kept and some pair `(x, c)` is hidden, it is uneven at `c`: the answer `c` belongs to `96` of at
most `96 · 96` triples with this summand (`unevenAt_besides`). So the trap of `JointTrapSilu`, which
the full table has, is gone when the triples of the one pair `(1, 0)` are taken away, at the shape
and the constants of the seeds (`hidden_pair_ends_trap`).

The seeds see half of the other triples only. Their seen halves are uneven at `59` to `67` of the
`97` numbers `c`, by a count with the program's split, so `uneven_leaves_silence` is about them too;
this count is not proved here.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (analyticAt_silu silu)

namespace Transformer.CapriMilli.Wide

attribute [local instance] fact97

open scoped Classical in
/-- All triples but those of the hidden pairs `(a / b, c)`. -/
noncomputable def besides (hidden : Set (ZMod 97 × ZMod 97)) : Finset Question :=
  Finset.univ.filter fun question =>
    (question.1.1 / (question.1.2 : ZMod 97), question.2) ∉ hidden

theorem mem_besides {hidden : Set (ZMod 97 × ZMod 97)} {question : Question} :
    question ∈ besides hidden ↔
      (question.1.1 / (question.1.2 : ZMod 97), question.2) ∉ hidden := by
  classical
  simp only [besides, Finset.mem_filter, Finset.mem_univ, true_and]

/-- **A missing pair makes a set of triples uneven**: if all triples `(0, b, c)` are seen for one
`c`, and no triple `(a, b, c)` with one certain quotient `a / b`, the set is uneven at this `c`. -/
theorem unevenAt_of_missing {seen : Finset Question} {quotient summand : ZMod 97}
    (zeros : ∀ denominator, ((0, denominator), summand) ∈ seen)
    (missing : ∀ question ∈ seen, question.2 = summand →
      question.1.1 / (question.1.2 : ZMod 97) ≠ quotient) : UnevenAt seen summand := by
  classical
  have units : Fintype.card (ZMod 97)ˣ = 96 := by
    rw [ZMod.card_units_eq_totient, Nat.totient_prime (by norm_num)]
  have right : 96 ≤ rightAt seen summand := by
    rw [← units, ← Finset.card_univ]
    refine Finset.card_le_card_of_injOn (fun denominator => ((0, denominator), summand))
      (fun denominator _ => ?_) fun first _ second _ same => by simpa using same
    exact Finset.mem_coe.2 (Finset.mem_filter.2 ⟨zeros denominator, rfl, by simp [answer]⟩)
  have all : seenAt seen summand ≤ 96 * 96 := by
    obtain ⟨targets, mem_targets, size⟩ : ∃ targets : Finset ((ZMod 97)ˣ × ZMod 97),
        (∀ pair : (ZMod 97)ˣ × ZMod 97, pair.2 ≠ quotient → pair ∈ targets) ∧
          targets.card = 96 * 96 := by
      refine ⟨Finset.univ ×ˢ Finset.univ.erase quotient, fun pair different => ?_, ?_⟩
      · simp only [Finset.mem_product, Finset.mem_univ, Finset.mem_erase, true_and, and_true]
        exact different
      · rw [Finset.card_product, Finset.card_univ, units, Finset.card_erase_of_mem
          (Finset.mem_univ _), Finset.card_univ, ZMod.card]
    rw [← size]
    refine Finset.card_le_card_of_injOn (fun question =>
      (question.1.2, question.1.1 / (question.1.2 : ZMod 97))) (fun question member => ?_)
        fun first first_member second second_member same => ?_
    · obtain ⟨inside, last⟩ := Finset.mem_filter.1 (Finset.mem_coe.1 member)
      exact Finset.mem_coe.2 (mem_targets _ (missing question inside last))
    · obtain ⟨denominators, quotients⟩ := Prod.mk.inj same
      rw [denominators] at quotients
      exact Prod.ext (Prod.ext ((div_left_inj₀ second.1.2.ne_zero).1 quotients) denominators)
        ((Finset.mem_filter.1 (Finset.mem_coe.1 first_member)).2.trans
          (Finset.mem_filter.1 (Finset.mem_coe.1 second_member)).2.symm)
  unfold UnevenAt
  omega

/-- **A hidden pair makes the full table uneven** at its summand, if `(0, c)` is kept. -/
theorem unevenAt_besides {hidden : Set (ZMod 97 × ZMod 97)} {quotient summand : ZMod 97}
    (kept : (0, summand) ∉ hidden) (gone : (quotient, summand) ∈ hidden) :
    UnevenAt (besides hidden) summand := by
  refine unevenAt_of_missing (quotient := quotient) (fun denominator => ?_) fun question => ?_
  · rw [mem_besides]
    simpa only [zero_div] using kept
  rw [mem_besides]
  rintro outside rfl rfl
  exact outside gone

/-- **No ball around the zero weights is a trap for all rates when the seen triples are uneven**:
this is the statement of `activation_fails_with_positive_probability` for a ball, denied. For every
`radius` and `tolerance` there are a rate up to `1 / decay` and a start in the ball from which it is
not true that all numbers stay within `tolerance` of the zero weights with the program's offsets and
gains, and the run converges to weights with all logits `0`. -/
theorem uneven_no_trapped_ball {shape : Shape} {activation : ℝ → ℝ}
    (smooth : ∀ value, AnalyticAt ℝ activation value) {seen : Finset Question} {summand : ZMod 97}
    (uneven : UnevenAt seen summand) {beta1 beta2 eps decay radius : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (small : eps * decay ≤ 1 / 10 ^ 4) (radius_pos : 0 < radius)
    (tolerance : ℝ) (warmup : ℕ) : ∃ rate, 0 < rate ∧ rate * decay ≤ 1 ∧
      ∃ start : Weights (divisionShape shape), (∀ coordinate,
        |start coordinate - silentStart (divisionShape shape) coordinate| < radius) ∧
        let path : ℕ → Weights (divisionShape shape) := fun step =>
          (scheduledAdamRun (programRate rate warmup) (coordinateDecay decay decays) beta1 beta2 eps
            (fun _ => programFieldWith activation seen) start step).params
        ¬ ((∀ step coordinate, |path step coordinate -
            silentStart (divisionShape shape) coordinate| < tolerance) ∧
          ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
            ∀ question : Question, questionLogitsWith activation limit question = 0) := by
  obtain ⟨starts, -, positive, near, gap, -, rateBound, rateBound_pos, leaves⟩ :=
    uneven_leaves_silence (shape := shape) smooth uneven beta1_nonneg beta1_lt beta2_nonneg beta2_lt
      eps_pos decay_pos small radius_pos (1 + tolerance) (variance := 1) fun _ _ => one_pos
  obtain ⟨start, member⟩ : starts.Nonempty := nonempty_of_measure_ne_zero positive.ne'
  refine ⟨min rateBound (1 / decay), by positivity,
    (le_div_iff₀ decay_pos).1 (min_le_right _ _), start, near start member, ?_⟩
  intro path trapped
  obtain ⟨stays, limit, converges, zero⟩ := trapped
  have rates_mem (update : ℕ) := programRate_mem (rate := min rateBound (1 / decay))
    (by positivity) warmup update
  obtain ⟨past, coordinate, free, passed⟩ | ⟨question, -, wrong⟩ := (leaves _ (fun update =>
    ⟨(rates_mem update).1, (rates_mem update).2.trans (min_le_left _ _)⟩) _
      (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) member).2 (WithLp.toLp 2 limit) converges
  · have center : |silentStart (divisionShape shape) coordinate| ≤ 1 := by
      change |if decays coordinate then 0 else undecayedStart (divisionShape shape) coordinate| ≤ 1
      rw [ite_eq_right free]
      cases coordinate <;> simp [undecayedStart]
    have moved := stays past coordinate
    have triangle := abs_sub_abs_le_abs_sub (path past coordinate)
      (silentStart (divisionShape shape) coordinate)
    linarith
  · exact wrong (zero question)

/-- **The network, the constants and the start of the seeds, the full table without one pair: the
zero weights do not hold every run near them.** In every ball around them there are starts, an open
set of positive probability, from which the loss of the run stays below `log 97` by a fixed amount
for every number of updates of the program's schedule at any small peak rate, or an offset or a gain
passes `bound`. With the full table there is a ball from which all runs go to zero logits
(`silu_fails_with_positive_probability`). -/
theorem hidden_pair_ends_trap {radius : ℝ} (radius_pos : 0 < radius) (bound : ℝ) :
    ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
      0 < initialLaw decays (programVariance trainedShape) (undecayedStart trainedShape) starts ∧
      (∀ start ∈ starts, ∀ coordinate,
        |start coordinate - silentStart trainedShape coordinate| < radius) ∧
      ∃ gap > 0, ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ updates,
        ∀ start ∈ starts, ∀ step, (∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧
            bound < |(seedRun (besides {(1, 0)}) rate updates start past).params coordinate|) ∨
          meanLossWith (shape := trainedShape) silu (besides {(1, 0)}) (WithLp.toLp 2
            (seedRun (besides {(1, 0)}) rate updates start step).params) ≤ Real.log 97 - gap := by
  obtain ⟨starts, isOpen, positive, near, gap, gap_pos, rateBound, rateBound_pos, leaves⟩ :=
    uneven_leaves_silence (shape := trainedShape) analyticAt_silu
      (unevenAt_besides (hidden := {(1, 0)}) (quotient := 1) (summand := 0) (by
        simp [show (0 : ZMod 97) ≠ 1 by decide]) rfl)
      (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) radius_pos
      bound (variance := programVariance trainedShape)
      fun coordinate _ => programVariance_pos (by decide) coordinate
  refine ⟨starts, isOpen, positive, near, gap, gap_pos, rateBound, rateBound_pos,
    fun rate rate_nonneg rate_le updates start member => (leaves _ (fun update => ?_) _
      (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) member).1⟩
  have rates_mem := scheduleRate_mem rate_nonneg (programWarmup updates) (programCooldown updates)
    updates update
  exact ⟨rates_mem.1, rates_mem.2.trans rate_le⟩

/-! The witness, with the radius `1` and the bound `128`. -/

example := hidden_pair_ends_trap one_pos 128

example := uneven_no_trapped_ball (shape := trainedShape) analyticAt_silu (seen := besides {(1, 0)})
  (unevenAt_besides (quotient := 1) (summand := 0) (by simp [show (0 : ZMod 97) ≠ 1 by decide]) rfl)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos 1 4410

end Transformer.CapriMilli.Wide
