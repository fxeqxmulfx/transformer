module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Recorded
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.TurnedRegion
public import Transformer.Grokking.Protocol.AdamConvergence.RegionAnswers

/-!
# At the real width 2 a ball of starts ends at wrong answers, for a table that the width can hold

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss); the
task `(a / b + c) mod 97` and the constants of `Recorded`. The statements are not there; that a region
with a wall of the energy keeps a run is `exists_starts_run_mem`.

Two real units hold the whole table (`realOutput_two_units`). Still full-batch AdamW does not come to
right answers from almost every start: for a seen set between `fewPairs` and `mostPairs` there is an
open set of starts from which, at every small rate, some seen question is answered wrongly after every
update and in the limit (`exists_starts_never_right`). Around these starts the summand `0` is turned
over against the summand `1`, so one of four seen questions is wrong (`exists_wrong_of_turns`), and to
turn it back the run would have to pass an energy of `47 / count` (`loss_ge_of_turn_eq_zero`), where it
starts below `28 / count`.

So `RealRunAnswers` is false there (`not_realRunAnswers_two_units`), and there are second-order limits
that answer a seen question wrongly (`exists_wrong_second_order_limit`). For one and the same set of
`9219` of the `9409` pairs `(a / b, c)`, `ε = 10⁻⁸` and the decay `10⁻⁴` it is true at the width `128`
and false at the width `2` (`realRunAnswers_depends_on_width`).

What this does not say: anything about a width above `2`. The seen sets are made for the purpose: of
the summand `0` they have three quotients and of the quotient `25` one summand. They are no random
part of the table.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {asked : Set (ZMod 97 × ZMod 97)} {count eps decay : ℝ}

/-- The energy of the reflected weights is at most `28 / count`. -/
lemma energy_reflected_le (most : asked ⊆ mostPairs) (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 4) (strength : count * eps * decay ≤ 1 / 10 ^ 4) :
    energy (realWaveLoss (askedQuestions asked) count) (fun _ => true) eps decay
      (WithLp.toLp 2 reflected) ≤ 28 / count := by
  have loss := fitLoss_reflected_le most
  have penalty := mul_le_mul_of_nonneg_left (sum_adamPenalty_reflected_le decay_pos (by linarith))
    (mul_pos count_pos eps_pos).le
  rw [energy, le_div_iff₀ count_pos, add_mul, realWaveLoss, div_mul_cancel₀ _ count_pos.ne']
  simp only [ite_true]
  nlinarith

/-- **An open set of starts from which full-batch AdamW never answers all seen questions, at the real
width `2`.** Let the seen pairs `(a / b, c)` be a set between `fewPairs` and `mostPairs`, and let
`decay ≤ 1 / 4` and `count · ε · decay ≤ 10⁻⁴`. For all `0 ≤ β₁, β₂ < 1` and every warmup there are an
open set of starts, which contains `reflected`, and a bound on the rate. At every rate below it the run
from every start of the set converges, and after every update, and in the limit, some seen question is
answered wrongly.

Not promised: the size of the set, or the value of the bound; anything about a width above `2`, or
about a seen set that is drawn at random. -/
theorem exists_starts_never_right (few : fewPairs ⊆ asked) (most : asked ⊆ mostPairs)
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 4)
    (strength : count * eps * decay ≤ 1 / 10 ^ 4) {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (warmup : ℕ) :
    ∃ starts : Set (RealPlace (ZMod 97) Pair (Fin 2) → ℝ), IsOpen starts ∧ reflected ∈ starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField (realWaveLoss (askedQuestions asked) count)) start step).params
        (∀ step, ∃ question ∈ askedQuestions asked, ¬ Answers (realOutput (run step)) question) ∧
          ∃ limit, Tendsto run atTop (𝓝 limit) ∧
            ∃ question ∈ askedQuestions asked, ¬ Answers (realOutput limit) question := by
  obtain ⟨compact, inner, wall⟩ := turnedRegion_walled (asked := asked) few count_pos eps_pos decay_pos
  have low := energy_reflected_le most count_pos eps_pos decay_pos decay_le strength
  have below (first second : ℝ) (less : first < second) : first / count < second / count :=
    div_lt_div_of_pos_right less count_pos
  have inside (place : RealPlace (ZMod 97) Pair (Fin 2)) :
      decay * |(WithLp.toLp 2 reflected : EuclideanSpace ℝ _) place| < 1 := by
    have small := mul_le_mul_of_nonneg_left (abs_reflected_le place) decay_pos.le
    change decay * |reflected place| < 1
    linarith
  obtain ⟨down, up⟩ := turnOf_reflected
  have member := inner (WithLp.toLp 2 reflected) inside (by rw [down]; norm_num) (by rw [up]; norm_num)
    (low.trans_lt (below 28 46 (by norm_num)))
  obtain ⟨starts, isOpen, start_mem, -, rateBound, rateBound_pos, runs⟩ := exists_starts_run_mem
    (analyticAt_realWaveLoss (askedQuestions asked) count) (fun _ => true) (damping := fun _ _ => 1)
      (fun _ _ => one_pos) (fun _ _ => le_rfl) (fun _ _ _ => rfl) (fun _ => LocallyLipschitz.const 1)
        warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos compact subset_rfl
          (fun point near place _ => near.1.1 place rfl) (below 45 46 (by norm_num)) wall
            (variance := fun _ => 1) (fun _ _ => one_pos) (fixed := 0) member
              (low.trans_lt (below 28 45 (by norm_num))) (by simp)
  refine ⟨starts, isOpen, start_mem, rateBound, rateBound_pos, fun rate rate_pos rate_lt start near =>
    ?_⟩
  obtain ⟨stays, limit, limit_mem, tends, -⟩ := runs rate rate_pos rate_lt start near
  simp only [one_mul, partialAdamRun_of_forall_decays _ (fun _ => rfl)] at stays tends
  exact ⟨fun step => exists_wrong_of_mem few count_pos eps_pos decay_pos (stays step), limit, tends,
    exists_wrong_of_mem few count_pos eps_pos decay_pos limit_mem⟩

/-- What holds for almost every start of the box `|x i| ≤ 2` holds for some start of an open set around the
reflected weights. -/
lemma exists_start_of_ae {starts : Set (RealPlace (ZMod 97) Pair (Fin 2) → ℝ)} (isOpen : IsOpen starts)
    (start_mem : reflected ∈ starts) {property : (RealPlace (ZMod 97) Pair (Fin 2) → ℝ) → Prop}
    (almost : ∀ᵐ start : RealPlace (ZMod 97) Pair (Fin 2) → ℝ, (∀ place, |start place| ≤ 2) →
      property start) : ∃ start ∈ starts, property start := by
  obtain ⟨start, ⟨near, close⟩, holds⟩ := (Measure.dense_of_ae almost).inter_open_nonempty
    (starts ∩ Metric.ball reflected 1) (isOpen.inter Metric.isOpen_ball)
      ⟨reflected, start_mem, Metric.mem_ball_self one_pos⟩
  refine ⟨start, near, holds fun place => ?_⟩
  have apart := (norm_le_pi_norm (start - reflected) place).trans (mem_ball_iff_norm.1 close).le
  rw [Pi.sub_apply, Real.norm_eq_abs] at apart
  linarith [abs_reflected_le place, abs_sub_abs_le_abs_sub (start place) (reflected place)]

/-- **The theorem of `Recorded` is false at the real width `2`** for these seen sets, although two units
hold the whole table (`realOutput_two_units`). -/
theorem not_realRunAnswers_two_units (few : fewPairs ⊆ asked) (most : asked ⊆ mostPairs)
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 4)
    (strength : count * eps * decay ≤ 1 / 10 ^ 4) :
    ¬ RealRunAnswers (askedQuestions asked) (askedQuestions asked) count eps decay (Fin 2) := by
  intro answers
  obtain ⟨starts, isOpen, start_mem, never, never_pos, wrong⟩ := exists_starts_never_right few most
    count_pos eps_pos decay_pos decay_le strength (beta1 := 0) (beta2 := 0) le_rfl one_pos le_rfl
      one_pos 0
  obtain ⟨rateBound, rateBound_pos, right⟩ := answers 0 0 le_rfl one_pos le_rfl one_pos 0 2
    (by linarith)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between (lt_min never_pos rateBound_pos)
  obtain ⟨start, near, limit, tends, correct, -⟩ := exists_start_of_ae isOpen start_mem
    (right rate rate_pos (rate_lt.trans_le (min_le_right _ _)))
  obtain ⟨-, other, tends', question, member, fails⟩ :=
    wrong rate rate_pos (rate_lt.trans_le (min_le_left _ _)) start near
  rw [tendsto_nhds_unique tends' tends] at fails
  exact fails (correct question member)

/-- **There are second-order limits of two real units that answer a seen question wrongly**: weights with
the identity of a limit of AdamW on the mean loss and a second-order form of at least `-margin |d|²`, for
every `margin > 0`. In `RealLimit` and `RealCurved` the loss is the sum, so `ε` is multiplied by
`count`. -/
theorem exists_wrong_second_order_limit (few : fewPairs ⊆ asked) (most : asked ⊆ mostPairs)
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 4)
    (strength : count * eps * decay ≤ 1 / 10 ^ 4) {margin : ℝ} (margin_pos : 0 < margin) :
    ∃ weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ,
      RealLimit (Prod.swap ⁻¹' askedQuestions asked) waveTable (count * eps) decay (readoutOf weights)
        (codeOf weights) ∧
      RealCurved (Prod.swap ⁻¹' askedQuestions asked) waveTable (count * eps) decay margin
        (readoutOf weights) (codeOf weights) ∧
      ∃ question ∈ askedQuestions asked, ¬ Answers (realOutput weights) question := by
  obtain ⟨starts, isOpen, start_mem, never, never_pos, wrong⟩ := exists_starts_never_right few most
    count_pos eps_pos decay_pos decay_le strength (beta1 := 0) (beta2 := 0) le_rfl one_pos le_rfl
      one_pos 0
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rateBound_of_real_second_order
    (seen := Prod.swap ⁻¹' askedQuestions asked) (table := waveTable) (width := Fin 2) count_pos
      eps_pos decay_pos margin_pos (fun weights limit curved => And.intro limit curved) (beta1 := 0)
        (beta2 := 0) le_rfl one_pos le_rfl one_pos 0 (size := 2) (by linarith)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between (lt_min never_pos rateBound_pos)
  obtain ⟨start, near, limit, tends, isLimit, isCurved⟩ := exists_start_of_ae isOpen start_mem
    (converges rate rate_pos (rate_lt.trans_le (min_le_right _ _)))
  obtain ⟨-, other, tends', fails⟩ :=
    wrong rate rate_pos (rate_lt.trans_le (min_le_left _ _)) start near
  rw [realWaveLoss_eq] at tends'
  rw [tendsto_nhds_unique tends' tends] at fails
  exact ⟨limit, isLimit, isCurved, fails⟩

/-- **The width decides.** For one set of `9219` of the `9409` pairs `(a / b, c)`, the mean loss over all
their triples, `ε = 10⁻⁸` and the decay `10⁻⁴`, almost every start of a box ends at right answers to all
seen questions at the real width `128` (`realRunAnswers_recorded`), and not at the width `2`, there also
not at the decay `0.01`. -/
theorem realRunAnswers_depends_on_width :
    RealRunAnswers (askedQuestions mostPairs) (askedQuestions mostPairs)
        (askedQuestions mostPairs).ncard (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 128) ∧
      ¬ RealRunAnswers (askedQuestions mostPairs) (askedQuestions mostPairs)
        (askedQuestions mostPairs).ncard (1 / 10 ^ 8) (1 / 10 ^ 4) (Fin 2) ∧
      ¬ RealRunAnswers (askedQuestions mostPairs) (askedQuestions mostPairs)
        (askedQuestions mostPairs).ncard (1 / 10 ^ 8) (1 / 100) (Fin 2) := by
  have count : ((askedQuestions mostPairs).ncard : ℝ) = 885024 := by
    rw [ncard_askedQuestions, ncard_mostPairs]
    norm_num
  refine ⟨realRunAnswers_recorded _ (by rw [ncard_mostPairs]; norm_num) (by simp),
    not_realRunAnswers_two_units fewPairs_subset_mostPairs subset_rfl (by rw [count]; norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by rw [count]; norm_num),
    not_realRunAnswers_two_units fewPairs_subset_mostPairs subset_rfl (by rw [count]; norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by rw [count]; norm_num)⟩

/-- The six pairs alone, `576` triples, the recorded `ε` and the decay `0.01`. -/
example := exists_starts_never_right (asked := fewPairs) subset_rfl fewPairs_subset_mostPairs
  (count := 576) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) 10

example := exists_wrong_second_order_limit fewPairs_subset_mostPairs subset_rfl (count := 885024)
  (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (margin := 1 / 10 ^ 9) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
