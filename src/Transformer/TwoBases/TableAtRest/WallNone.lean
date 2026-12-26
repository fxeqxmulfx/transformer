module

public import Transformer.TwoBases.TableAtRest.Wall

/-!
# Without weight decay there is no wall

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. That silent units
stay silent beside a table is the work of the decay (`Wall.lean`). Without it one unit that reads
one seen pair and writes its answer lowers the loss at every size, so silent units beside a layer
are no local minimum. The loss falls there with the cube of the unit's size, which is slow at first.

* `crossEntropy_raised_lt`: a higher score of the answer lowers the cross-entropy.
* `silent_not_isLocalMin`: no layer with a silent unit beside it is a local minimum of the loss
  alone.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology
open Transformer.DirichletClocks (crossEntropy sum_exp_pos)

/-- A higher score of the answer alone lowers the cross-entropy, if there is another candidate. -/
lemma crossEntropy_raised_lt {ι : Type*} [Fintype ι] [DecidableEq ι] (scores : ι → ℝ)
    {answer other : ι} (wrong : other ≠ answer) {gain : ℝ} (positive : 0 < gain) :
    crossEntropy (scores + gain • Pi.single answer 1) answer < crossEntropy scores answer := by
  have grown : ∑ q, Real.exp ((scores + gain • Pi.single answer 1 : ι → ℝ) q) <
      Real.exp gain * ∑ q, Real.exp (scores q) := by
    rw [mul_sum]
    refine sum_lt_sum (fun q _ => ?_) ⟨other, mem_univ _, ?_⟩
    · rw [← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      rcases eq_or_ne q answer with same | apart
      · simp [same, add_comm]
      · simp [Pi.single_eq_of_ne apart, positive.le]
    · rw [← Real.exp_add]
      exact Real.exp_lt_exp.mpr (by simp [Pi.single_eq_of_ne wrong, positive])
  have logs := Real.log_lt_log (sum_exp_pos _ answer) grown
  rw [Real.log_mul (Real.exp_pos _).ne' (sum_exp_pos scores answer).ne', Real.log_exp] at logs
  simp only [crossEntropy]
  have raised : (scores + gain • Pi.single answer 1 : ι → ℝ) answer = scores answer + gain := by simp
  rw [raised]
  linarith

variable {k m G : Type*} [Fintype k] [Fintype m] [Fintype G] [AddCommGroup G]
  {seen : Finset (G × G)}

/-- **Without decay a layer with at least one silent unit is no local minimum**, whatever the other
units are: the silent one can be moved by as little as wanted so that the loss on the seen pairs falls.
There are at least two candidates and at least one seen pair. -/
theorem silent_not_isLocalMin [Nonempty m] [Nontrivial G] (some : seen.Nonempty)
    (old : Weights k G) :
    ¬IsLocalMin (objective (seenLoss seen) 0) (beside old (0 : Weights m G)) := by
  classical
  intro rest
  obtain ⟨⟨x, c⟩, member⟩ := some
  obtain ⟨unit⟩ := ‹Nonempty m›
  obtain ⟨other, wrong⟩ := exists_ne (x + c)
  let new : ℝ → Weights m G := fun size =>
    (fun j => if j = unit then size • Pi.single x 1 else 0,
      fun j => if j = unit then size • Pi.single c 1 else 0,
      fun j => if j = unit then size • Pi.single (x + c) 1 else 0)
  have new_scores : ∀ size, layerScores (new size) = fun first second =>
      if (first, second) = (x, c) then size ^ 3 • Pi.single (x + c) 1 else 0 := fun size => by
    ext first second q
    simp only [layerScores, new, unitProduct]
    rw [Fintype.sum_eq_single unit fun j apart => by simp [apart]]
    by_cases one : first = x <;> by_cases two : second = c <;>
      simp [one, two]
    ring
  have continuous : Continuous fun size => beside old (new size) := by
    refine (continuous_pi fun j => ?_).prodMk ((continuous_pi fun j => ?_).prodMk
      (continuous_pi fun j => ?_)) <;> rcases j with j | j <;>
      simp only [Sum.elim_inl, Sum.elim_inr, new] <;>
      first | exact continuous_const | (split_ifs <;> fun_prop)
  have start : beside old (new 0) = beside old (0 : Weights m G) := by
    congr 1
    refine Prod.ext ?_ (Prod.ext ?_ ?_) <;>
    · ext j place
      simp [new]
  have near := continuous.tendsto 0
  rw [start] at near
  obtain ⟨size, above, positive⟩ := ((near.eventually rest).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Set.Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
  refine absurd above (not_le.mpr ?_)
  rw [objective_beside_zero, objective, objective, scores_beside, zero_div, zero_mul, zero_mul,
    add_zero, add_zero, new_scores, seenLoss, seenLoss]
  refine div_lt_div_of_pos_right (sum_lt_sum (fun pair _ => ?_) ⟨_, member, ?_⟩)
    (by exact_mod_cast card_pos.mpr ⟨_, member⟩)
  · by_cases same : pair = (x, c)
    · rw [same]
      simpa using (crossEntropy_raised_lt (layerScores old x c) wrong (pow_pos positive 3)).le
    · refine le_of_eq (congrArg (crossEntropy · (pair.1 + pair.2)) ?_)
      change layerScores old pair.1 pair.2 + (if (pair.1, pair.2) = (x, c) then _ else 0) = _
      rw [ite_eq_right same, add_zero]
  · simpa using crossEntropy_raised_lt (layerScores old x c) wrong (pow_pos positive 3)

/-- Silent units beside the table of five numbers. -/
example : ¬IsLocalMin (objective (seenLoss (univ : Finset (ZMod 5 × ZMod 5))) 0)
    (beside (pairTable univ (peak 1 0) (peak 1 0) (peak 1 0)) (0 : Weights (Fin 4) (ZMod 5))) := by
  have : Fact (1 < 5) := ⟨by norm_num⟩
  exact silent_not_isLocalMin univ_nonempty _

end Transformer.TwoBases.TableAtRest
