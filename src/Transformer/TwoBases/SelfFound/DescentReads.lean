module

public import Transformer.TwoBases.SelfFound.DescentFade

/-!
# When one function of a unit dies out, the other two still read the table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table.

`readLeft` and `readRight` are what the table holds for the first and for the second function of a
unit. For the labels of a sum they are zero when the function holds only characters that the table
lacks. A step of `descend` changes them by a shrinking of themselves and by a term that goes through
the last function: `readLeft` moves by at most a constant times `readRight` times the size of the
last function, and the other way round (`norm_readLeft_pull_le`).

So let the last function die out while the other two do not. By `FallingRun.fades_fast` its sizes
have a finite sum, and by `exists_zero_of_summable_share` what the table holds for the other two
does not go to zero (`FallingRun.reads_of_fades`), if it is never zero during the run.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- What the table holds for a function of the first input. -/
def readLeft (table : A → B → C → ℂ) (left : A → ℂ) (second : B) (answer : C) : ℂ :=
  ∑ a, table a second answer * conj (left a)

/-- What the table holds for a function of the second input. -/
def readRight (table : A → B → C → ℂ) (right : B → ℂ) (first : A) (answer : C) : ℂ :=
  ∑ b, table first b answer * conj (right b)

/-- How much a table can enlarge what is read through it twice. -/
noncomputable def tableBound (table : A → B → C → ℂ) : ℝ :=
  Fintype.card C * ∑ a, ∑ b, ∑ c, ‖table a b c‖

lemma tableBound_nonneg (table : A → B → C → ℂ) : 0 ≤ tableBound table := by
  unfold tableBound
  positivity

private lemma norm_le_size (function : C → ℂ) (c : C) : ‖function c‖ ≤ size function := by
  refine Real.le_sqrt_of_sq_le ?_
  exact single_le_sum (f := fun c => ‖function c‖ ^ 2) (fun _ _ => sq_nonneg _) (mem_univ c)

private lemma norm_pull_le {X : Type*} [Fintype X] (held : X → C → ℂ) (out : C → ℂ) (x : X) :
    ‖∑ c, held x c * conj (out c)‖ ≤ Fintype.card C * (‖held‖ * size out) := by
  refine (norm_sum_le _ _).trans ((sum_le_sum fun c _ => ?_).trans_eq
    (by rw [sum_const, nsmul_eq_mul, card_univ]))
  rw [norm_mul, RCLike.norm_conj]
  exact mul_le_mul ((norm_le_pi_norm (held x) c).trans (norm_le_pi_norm held x))
    (norm_le_size out c) (norm_nonneg _) (norm_nonneg _)

/-- **What a table holds for a pull is at most a constant times what it holds for the function
behind the pull**, times the size of the last function. -/
lemma norm_readLeft_pull_le (table : A → B → C → ℂ) (right : B → ℂ) (out : C → ℂ) :
    ‖readLeft table (pullLeft table right out)‖ ≤
      tableBound table * (‖readRight table right‖ * size out) := by
  have pull : pullLeft table right out =
      fun a => ∑ c, readRight table right a c * conj (out c) := by
    funext a
    simp only [pullLeft, readRight, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun c _ => sum_congr rfl fun b _ => by ring
  have bound_nonneg : 0 ≤ ‖readRight table right‖ * size out :=
    mul_nonneg (norm_nonneg _) (size_nonneg _)
  have total_nonneg := mul_nonneg (tableBound_nonneg table) bound_nonneg
  refine (pi_norm_le_iff_of_nonneg total_nonneg).mpr fun b =>
    (pi_norm_le_iff_of_nonneg total_nonneg).mpr fun c => ?_
  rw [readLeft, pull]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ a, ‖table a b c * conj (∑ c, readRight table right a c * conj (out c))‖
      ≤ ∑ a, ‖table a b c‖ * (Fintype.card C * (‖readRight table right‖ * size out)) := by
        refine sum_le_sum fun a _ => ?_
        rw [norm_mul, RCLike.norm_conj]
        exact mul_le_mul_of_nonneg_left (norm_pull_le _ out a) (norm_nonneg _)
    _ = (∑ a, ‖table a b c‖) * (Fintype.card C * (‖readRight table right‖ * size out)) := by
        rw [sum_mul]
    _ ≤ (∑ a, ∑ b, ∑ c, ‖table a b c‖) *
        (Fintype.card C * (‖readRight table right‖ * size out)) := by
        refine mul_le_mul_of_nonneg_right (sum_le_sum fun a _ => ?_) (by positivity)
        exact (single_le_sum (f := fun c => ‖table a b c‖) (fun _ _ => norm_nonneg _)
          (mem_univ c)).trans (single_le_sum (f := fun b => ∑ c, ‖table a b c‖)
            (fun _ _ => sum_nonneg fun _ _ => norm_nonneg _) (mem_univ b))
    _ = _ := by rw [tableBound]; ring

/-- The same for the second function. -/
lemma norm_readRight_pull_le (table : A → B → C → ℂ) (left : A → ℂ) (out : C → ℂ) :
    ‖readRight table (pullRight table left out)‖ ≤
      tableBound table * (‖readLeft table left‖ * size out) := by
  have h := norm_readLeft_pull_le (fun b a c => table a b c) left out
  have same : tableBound (fun b a c => table a b c) = tableBound table := by
    rw [tableBound, tableBound, sum_comm]
  have pull : pullLeft (fun b a c => table a b c) left out = pullRight table left out := by
    funext b
    simp only [pullLeft, pullRight]
  rwa [same, pull] at h

omit [Fintype B] [Fintype C] in
lemma readLeft_step (table : A → B → C → ℂ) (rate shrink : ℝ) (left pull : A → ℂ) :
    readLeft table (left - rate • ((shrink : ℂ) • left - pull)) - readLeft table left =
      -(rate * shrink : ℝ) • readLeft table left + rate • readLeft table pull := by
  funext b c
  simp only [readLeft, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Complex.real_smul,
    mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  simp only [map_sub, map_mul, Complex.conj_ofReal]
  push_cast
  ring

omit [Fintype A] [Fintype C] in
lemma continuous_readRight (table : A → B → C → ℂ) : Continuous (readRight table) := by
  unfold readRight
  fun_prop

omit [Fintype B] [Fintype C] in
lemma continuous_readLeft (table : A → B → C → ℂ) : Continuous (readLeft table) := by
  unfold readLeft
  fun_prop

private lemma norm_step_le {space beside : Type*} [NormedAddCommGroup space]
    [NormedSpace ℝ space] [NormedAddCommGroup beside] {held pull : space} {other : beside}
    {rate shrink bound size total : ℝ} (rate_nonneg : 0 ≤ rate)
    (shrink_nonneg : 0 ≤ shrink) (size_nonneg : 0 ≤ size) (bound_nonneg : 0 ≤ bound)
    (shrink_le : shrink ≤ total * size) (pull_le : ‖pull‖ ≤ bound * (‖other‖ * size)) :
    ‖-(rate * shrink) • held + rate • pull‖ ≤
      rate * (total + bound) * size * (‖held‖ + ‖other‖) := by
  have total_nonneg : 0 ≤ total * size := shrink_nonneg.trans shrink_le
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, norm_neg, Real.norm_of_nonneg (mul_nonneg rate_nonneg shrink_nonneg),
    Real.norm_of_nonneg rate_nonneg]
  have one := mul_le_mul_of_nonneg_right shrink_le (norm_nonneg held)
  have two := mul_nonneg total_nonneg (norm_nonneg other)
  have three := mul_nonneg (mul_nonneg bound_nonneg size_nonneg) (norm_nonneg held)
  have four := mul_le_mul_of_nonneg_left (add_le_add one pull_le) rate_nonneg
  nlinarith [mul_nonneg rate_nonneg two, mul_nonneg rate_nonneg three]

/-- **When the last function dies out, the other two still read the table**, if the first one reads
it all along. -/
theorem FallingRun.reads_of_fades {rate : ℝ} {table : A → B → C → ℂ}
    {run : ℕ → ProductUnit A B C} (falling : FallingRun rate table run) (rate_pos : 0 < rate)
    {limit : ProductUnit A B C} (tends : Tendsto run atTop (𝓝 limit)) (first_ne : limit.1 ≠ 0)
    (second_ne : limit.2.1 ≠ 0) (last : limit.2.2 = 0)
    (reads : ∀ round, readLeft table (run round).1 ≠ 0) :
    readLeft table limit.1 ≠ 0 ∨ readRight table limit.2.1 ≠ 0 := by
  by_contra silent
  push Not at silent
  have first : Tendsto (fun round => readLeft table (run round).1) atTop (𝓝 0) :=
    silent.1 ▸ (((continuous_readLeft table).comp continuous_fst).tendsto limit).comp tends
  have second : Tendsto (fun round => readRight table (run round).2.1) atTop (𝓝 0) :=
    silent.2 ▸ (((continuous_readRight table).comp
      (continuous_fst.comp continuous_snd)).tendsto limit).comp tends
  have rates : Continuous fun unit : ProductUnit A B C =>
      size unit.1 ^ 2 * size unit.2.2 + size unit.2.1 ^ 2 * size unit.2.2 :=
    ((continuous_roleSize 0).mul (continuous_size.comp (continuous_snd.comp continuous_snd))).add
      ((continuous_roleSize 1).mul (continuous_size.comp (continuous_snd.comp continuous_snd)))
  obtain ⟨total, bounded⟩ := ((rates.tendsto limit).comp tends).bddAbove_range
  have bound (round : ℕ) := bounded (Set.mem_range_self round)
  simp only [Function.comp_apply] at bound
  have sizes (round : ℕ) := size_nonneg (run round).2.2
  have total_nonneg : 0 ≤ total := le_trans (add_nonneg
    (mul_nonneg (sq_nonneg _) (sizes 0)) (mul_nonneg (sq_nonneg _) (sizes 0))) (bound 0)
  have summable := (falling.fades_fast rate_pos tends first_ne second_ne last).mul_left
    (rate * (total + tableBound table))
  have share_nonneg (round : ℕ) :
      0 ≤ rate * (total + tableBound table) * size (run round).2.2 :=
    mul_nonneg (mul_nonneg rate_pos.le (add_nonneg total_nonneg (tableBound_nonneg table)))
      (sizes round)
  have first_moves (round : ℕ) : ‖readLeft table (run (round + 1)).1 -
      readLeft table (run round).1‖ ≤ rate * (total + tableBound table) * size (run round).2.2 *
        (‖readLeft table (run round).1‖ + ‖readRight table (run round).2.1‖) := by
    have step : (run (round + 1)).1 = _ := congrArg Prod.fst (falling.step round)
    rw [step]
    refine (congrArg norm (readLeft_step table rate _ _ _)).trans_le (norm_step_le rate_pos.le
      (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (sizes round) (tableBound_nonneg table) ?_
        (norm_readLeft_pull_le table _ _))
    have := bound round
    have := mul_nonneg (sq_nonneg (size (run round).1)) (sizes round)
    nlinarith [sizes round]
  have second_moves (round : ℕ) : ‖readRight table (run (round + 1)).2.1 -
      readRight table (run round).2.1‖ ≤ rate * (total + tableBound table) * size (run round).2.2 *
        (‖readLeft table (run round).1‖ + ‖readRight table (run round).2.1‖) := by
    have step : (run (round + 1)).2.1 = _ := congrArg (fun unit => unit.2.1) (falling.step round)
    rw [step, add_comm ‖readLeft table (run round).1‖]
    refine (congrArg norm (readLeft_step (fun b a c => table a b c) rate _ _ _)).trans_le
      (norm_step_le rate_pos.le (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (sizes round)
        (tableBound_nonneg table) ?_ (norm_readRight_pull_le table _ _))
    have := bound round
    have := mul_nonneg (sq_nonneg (size (run round).2.1)) (sizes round)
    nlinarith [sizes round]
  obtain ⟨round, zero, -⟩ := exists_zero_of_summable_share share_nonneg summable first_moves
    second_moves first second
  exact reads round zero

end Transformer.TwoBases.SelfFound
