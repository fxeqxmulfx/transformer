module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayLower
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayTree
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Hall

/-!
# One weight decay for every learnable set of questions

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, by
`review/flat_spectrum.md`, Theorem G, item 1, Theorem F, item 3, and *Training reaches the optimal
fit* (added), items WD2, WD7 and WD10.

Every learnable `Ω` has a plan with at least `δ = 97 / 9408` on a connected set of questions
(`exists_plan_ge_of_learnable`): the slack `97` of Hall's condition, shared by the
`9312 + 97 − 1` cells of a spanning tree. By `answers_of_decay_le_div` the weight decay
`λ ≤ 10⁻¹² < δ / 10¹⁰` answers every question for every learnable `Ω`, at every width
(`answers_of_learnable`).

Gradient descent with weight decay reaches a decayed minimum from almost every start (WD10), and
answering is an open condition on the product. So the weight decay under which training answers
every question can be written down before `Ω` is seen: any `0 < λ ≤ 10⁻¹²`, for every learnable `Ω`
and every width at least `97` (`ae_tendsto_answers_of_learnable`). The rate still depends on `λ`,
`Ω` and the level of the start.

The number `10⁻¹²` covers the worst learnable `Ω`; for a given `Ω`, `answers_of_decay_mul_lt_one`
gives a larger one, up to `√903264 = 950.4…` on the full table.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Filter Topology MeasureTheory Training

attribute [local instance] fact97

variable {k : Type*} [Fintype k] {Ω : Set Question} {decay : ℝ} {U : Matrix Pair k ℂ}
  {V : Matrix (ZMod 97) k ℂ}

/-- **A learnable set carries a plan with mass `97 / 9408` on a spanning tree**: rows `R` that miss
a summand have `97 #R < 9312 #N(R)`, both sides multiples of `97`, so the slack of Hall's condition
is at least `97`, and a spanning tree has at most `9408` cells. -/
theorem exists_plan_ge_of_learnable (seen : Learnable Ω) :
    ∃ (plan : Pair → ZMod 97 → ℝ) (S : Set Question),
      IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan ∧ (patternGraph S).Connected ∧
        ∀ cell ∈ S, 97 / 9408 ≤ plan cell.1 cell.2 := by
  obtain ⟨plan, transport, connected⟩ := seen
  obtain ⟨S, subset, tree, few⟩ := exists_connected_ncard_lt connected
  rw [card_pair, ZMod.card] at few
  have few_real : (S.ncard : ℝ) ≤ 9408 := by exact_mod_cast Nat.lt_succ_iff.mp few
  have inside : S ⊆ Ω := fun cell member => by
    by_contra outside
    exact (subset member : 0 < plan cell.1 cell.2).ne' (transport.2.1 cell.1 cell.2 outside)
  have strict := strictHall_of_connected transport connected
  obtain ⟨spread, isPlan, bounded⟩ := exists_isTransportPlan_ge_of_subset inside
    (rowMass := fun _ => 97) (columnMass := fun _ => 9312) (share := 97 / 9408) (by norm_num)
    (fun _ => by rw [ZMod.card]; norm_num) (fun _ => by rw [card_pair]; norm_num)
    transport.sum_eq fun rows nonempty missing => by
      have less := strict rows nonempty missing
      rw [sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul] at less ⊢
      have whole : #rows < 96 * #(nbhd Ω rows) := by
        have : (#rows : ℝ) < 96 * #(nbhd Ω rows) := by linarith
        exact_mod_cast this
      have slack : (#rows : ℝ) + 1 ≤ 96 * #(nbhd Ω rows) := by exact_mod_cast whole
      linarith
  exact ⟨spread, S, isPlan, tree, bounded⟩

example := exists_plan_ge_of_learnable
  (learnable_of_forall_exists_mem (exists_mem_of_one_hidden ((0, 1), 0)))

/-- **One weight decay for every learnable set of questions** (squared loss,
`review/flat_spectrum.md`, Theorem G, item 1, with WD7): for `0 < λ ≤ 10⁻¹²` and any learnable `Ω`,
every decayed minimum, of any width, answers all `903264` questions. -/
theorem answers_of_learnable (seen : Learnable Ω) (decay_pos : 0 < decay)
    (small : decay ≤ 1 / 10 ^ 12) (minimal : IsDecayedMin (fitLoss Ω answerKernel) decay U V)
    (question : Question) : Answers (U * Vᴴ) question := by
  obtain ⟨plan, S, transport, connected, bounded⟩ := exists_plan_ge_of_learnable seen
  exact answers_of_decay_le_div transport (by norm_num) connected bounded decay_pos
    (small.trans (by norm_num)) minimal question

/-- **Training on the squared loss with an explicit weight decay answers every question of
`a / b + c` modulo 97** (`review/flat_spectrum.md`, items WD7 and WD10). For every learnable `Ω`,
every width at least `97`, every weight decay `0 < λ ≤ 10⁻¹²` and every level, all small enough
rates have: from almost every start of weight-decayed loss at most the level, gradient descent with
weight decay on the seen questions converges to factors of least weight-decayed loss among those
of every width, and from some step on the model answers all `903264` questions. -/
theorem ae_tendsto_answers_of_learnable (seen : Learnable Ω) (width : 97 ≤ Fintype.card k)
    (decay_pos : 0 < decay) (small : decay ≤ 1 / 10 ^ 12) (level : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : EuclideanSpace ℂ ((Pair ⊕ ZMod 97) × k),
        flatLoss (fitLoss Ω answerKernel) decay start ≤ level →
          ∃ (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
            Tendsto (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
              (factors start).1 (factors start).2) atTop (𝓝 (U, V)) ∧
            IsDecayedMin (fitLoss Ω answerKernel) decay U V ∧
            ∀ᶠ step in atTop, ∀ question, Answers
              ((decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                (factors start).1 (factors start).2 step).1 *
               (decayRun (fun X => mask Ω (X - answerKernel)) rate decay
                (factors start).1 (factors start).2 step).2ᴴ) question := by
  obtain ⟨rateBound, rateBound_pos, runs⟩ := exists_pos_ae_tendsto_decayRun_isDecayedMin (k := k)
    (fitLoss_first_order Ω answerKernel) (continuous_mask_sub Ω answerKernel)
    (analyticAt_fitLoss Ω answerKernel) decay_pos (fitLoss_nonneg Ω answerKernel) level
    (Or.inr (by rwa [ZMod.card]))
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [runs rate rate_pos rate_lt] with start converges below
  obtain ⟨U, V, limit, minimal⟩ := converges below
  exact ⟨U, V, limit, minimal, eventually_forall_answers
    ((continuous_mul_conjTranspose.tendsto (U, V)).comp limit)
    (answers_of_learnable seen decay_pos small minimal)⟩

/-- Hide any one question: training at width `97` with the weight decay `10⁻¹²` answers it. -/
example (hidden : Question) := ae_tendsto_answers_of_learnable (k := Fin 97)
  (learnable_of_forall_exists_mem (exists_mem_of_one_hidden hidden)) (Fintype.card_fin 97).ge
  (by norm_num) le_rfl 1

/-- Hide any one question: some decayed minimum at the weight decay `10⁻¹²` answers it. -/
example (hidden : Question) :
    ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
      Answers (U * Vᴴ) hidden := by
  obtain ⟨U, V, minimal⟩ :=
    exists_isDecayedMin_fitLoss {hidden}ᶜ answerKernel (lam := 1 / 10 ^ 12) (by norm_num)
  exact ⟨U, V, answers_of_learnable (learnable_of_forall_exists_mem
    (exists_mem_of_one_hidden hidden)) (by norm_num) le_rfl minimal hidden⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
