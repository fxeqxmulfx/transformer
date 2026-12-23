module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionWall

/-!
# A wall of the energy traps a path with short steps

Let a path start in a region with an energy of at most `level`, let its energy fall up to a geometric
memory of its past steps, and let the energy on the frontier of the region be at least `barrier`. If
`level` and all that the path can gain (`energy_le_of_mem`) are below `barrier`, the path never leaves
the region (`path_mem_of_wall`).

The proof is an induction over the steps. While the path has been in the region, its energy is at
most `level + (warmup + 1) · steepness · length + weight · (length / (1 - ratio))²`. If the next step
ended outside, it would cross the frontier at a point at most `length` away, whose energy is at most
`steepness · length` more. The hypothesis `small` says that this is less than `barrier`.

Only the energy on the frontier matters: the region need not be convex or connected, and the energy
inside may have many critical points. The path is not assumed to converge.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- **A wall of the energy keeps the path in the region.** A step from the region is at most `length`
long and ends in a convex set `outer` around the region, where the energy changes by at most
`steepness` times the distance; the energy falls up to the memory after the warmup; and on the
frontier of the region it is more than the start's `level` and all that the path can gain. -/
theorem path_mem_of_wall {space : Type*} [NormedAddCommGroup space] [NormedSpace ℝ space]
    {region outer : Set space} (region_subset : region ⊆ outer) (convex : Convex ℝ outer)
    {energy : space → ℝ} {path : ℕ → space} {warmup : ℕ}
    {ratio decrease perturbation steepness length level barrier : ℝ}
    (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1) (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (steepness_nonneg : 0 ≤ steepness) (length_nonneg : 0 ≤ length)
    (steep : ∀ first ∈ outer, ∀ second ∈ outer,
      energy second ≤ energy first + steepness * dist second first)
    (short : ∀ step, (∀ past ≤ step, path past ∈ region) →
      dist (path (step + 1)) (path step) ≤ length ∧ path (step + 1) ∈ outer)
    (descent : ∀ step, warmup < step → (∀ past ≤ step + 1, path past ∈ outer) →
      energy (path (step + 1)) ≤ energy (path step) -
        decrease * dist (path (step + 1)) (path step) ^ 2 +
          perturbation * geometricMemory ratio path step ^ 2)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy point)
    (small : level + (warmup + 2) * (steepness * length) +
      memoryWeight ratio decrease perturbation * (length / (1 - ratio)) ^ 2 < barrier)
    (start_mem : path 0 ∈ region) (start_le : energy (path 0) ≤ level) (step : ℕ) :
    path step ∈ region := by
  induction step using Nat.strong_induction_on with
  | _ step earlier =>
  cases step with
  | zero => exact start_mem
  | succ step =>
    have visited : ∀ past ≤ step, path past ∈ region := fun past before =>
      earlier past (Nat.lt_succ_of_le before)
    have within : ∀ past ≤ step + 1, path past ∈ outer := fun past before =>
      before.lt_or_eq.elim (fun less => region_subset (earlier past less))
        fun same => same ▸ (short step visited).2
    have moves : ∀ past < step, dist (path (past + 1)) (path past) ≤ length := fun past before =>
      (short past fun older older_le => visited older (older_le.trans before.le)).1
    by_contra outside
    obtain ⟨crossing, between, on_frontier⟩ :=
      exists_mem_segment_frontier (visited step le_rfl) outside
    have energy_le := energy_le_of_mem (warmup := warmup) ratio_nonneg ratio_lt perturbation_nonneg
      absorbed steepness_nonneg length_nonneg moves
      (fun past before => (steep _ (within past (by omega)) _ (within (past + 1) (by omega))).trans
        (add_le_add le_rfl (mul_le_mul_of_nonneg_left (moves past before) steepness_nonneg)))
      (fun past before late => descent past late fun older older_le => within older (by omega))
      start_le
    have crossing_mem : crossing ∈ outer := convex.segment_subset (within step (Nat.le_succ step))
      (within (step + 1) le_rfl) between
    have near : dist crossing (path step) ≤ length := by
      rw [dist_eq_norm]
      exact (norm_sub_le_of_mem_segment between).trans
        ((dist_eq_norm _ _).symm.trans_le (short step visited).1)
    have crossing_le := (steep _ (within step (Nat.le_succ step)) _ crossing_mem).trans
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left near steepness_nonneg))
    linarith [wall crossing on_frontier]

/-! The witness: the path `(1/2) ^ step` with the energy `x²` in the region `[-5, 5]`, on whose
frontier the energy is `25`. The start has the energy `1`, and in `[-6, 6]` the energy changes by at
most `12` times the distance. -/

example (step : ℕ) : (1 / 2 : ℝ) ^ step ∈ Set.Icc (-5 : ℝ) 5 :=
  path_mem_of_wall (outer := Set.Icc (-6 : ℝ) 6) (Set.Icc_subset_Icc (by norm_num) (by norm_num))
    (convex_Icc _ _) (energy := fun point => point ^ 2) (path := fun step => (1 / 2 : ℝ) ^ step)
    (warmup := 0) (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 8) (steepness := 12)
    (length := 1 / 2) (level := 1) (barrier := 25) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num)
    (fun first first_mem second second_mem => by
      have total : |second + first| ≤ 12 :=
        abs_le.2 ⟨by linarith [first_mem.1, second_mem.1], by linarith [first_mem.2, second_mem.2]⟩
      have product := mul_le_mul_of_nonneg_right total (abs_nonneg (second - first))
      rw [← abs_mul] at product
      rw [Real.dist_eq]
      nlinarith [le_abs_self ((second + first) * (second - first))])
    (fun step _ => ⟨dist_half_pow_le step, Set.Icc_subset_Icc (by norm_num) (by norm_num)
      (half_pow_mem_Icc (step + 1))⟩)
    (fun step _ _ => half_pow_descent_of_memory step _)
    (fun point member => by
      rw [frontier_Icc (by norm_num)] at member
      rcases member with rfl | rfl <;> norm_num)
    (by norm_num [memoryWeight]) (by norm_num) (by norm_num) step

end Transformer.Grokking.Protocol.AdamConvergence
