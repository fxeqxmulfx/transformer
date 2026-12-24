module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HallConnected
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HallPlan

/-!
# Which sets of questions `a / b + c` modulo 97 are learnable

Source: the task of `experiments/capri_milli_v3/README.md` with the notion `Learnable` of
`DivisionSum/Defs.lean`, and the supply–demand theorem of `review/flat_spectrum.md`, *Exact
recovery of a rank-one kernel*, Theorem F, item 3.

Call `R × J` a hole of `Ω` when `R` is a nonempty set of pairs, `J` a nonempty set of summands and
no question of `R × J` is seen. Then `Ω` is learnable exactly when every hole is small:
`#R < 96 (97 − #J)` (`learnable_iff_forall_exists_mem`).

A pair has mass `97` and a summand has mass `9312 = 96 · 97`. The rows `R` meet at most the
`97 − #J` summands outside `J`, so Hall's condition for `R` reads `97 #R ≤ 9312 (97 − #J)`, that
is `#R ≤ 96 (97 − #J)`. Both sides of the last inequality are whole numbers, so the strict form has
slack `1` in it and slack `97` in the masses. Since `97 = (1 / 9312) · 9312 · 97`, the share
`1 / 9312` can be set aside for each of the `9312 · 97` questions, and `Ω` carries a plan with mass
at least `1 / 9312` on every seen question (`exists_isTransportPlan_ge_of_forall_exists_mem`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset

/-- One hidden question leaves only the hole `1 × 1`, and `96 · 96 > 1`. -/
lemma exists_mem_of_one_hidden (hidden : Question) (pairs : Finset Pair) (nonempty : pairs.Nonempty)
    (summands : Finset (ZMod 97)) (summands_nonempty : summands.Nonempty)
    (large : 96 * (97 - #summands) ≤ #pairs) :
    ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ ({hidden}ᶜ : Set Question) := by
  by_contra! hole
  have equal {pair : Pair} (pair_mem : pair ∈ pairs) {summand : ZMod 97}
      (summand_mem : summand ∈ summands) : (pair, summand) = hidden := by
    simpa using hole pair pair_mem summand summand_mem
  obtain ⟨pair, pair_mem⟩ := nonempty
  obtain ⟨summand, summand_mem⟩ := summands_nonempty
  have one_pair : #pairs ≤ 1 := card_le_one.mpr fun first first_mem second second_mem =>
    congrArg Prod.fst ((equal first_mem summand_mem).trans (equal second_mem summand_mem).symm)
  have one_summand : #summands ≤ 1 := card_le_one.mpr fun first first_mem second second_mem =>
    congrArg Prod.snd ((equal pair_mem first_mem).trans (equal pair_mem second_mem).symm)
  omega

/-- Let every hole of `Ω` be small. If the pairs `R` miss a summand, their mass `97 #R` is at least
`97` below the mass `9312 #N(R)` of the summands they meet, since `#R + 1 ≤ 96 #N(R)`. -/
lemma mass_add_slack_le {Ω : Set Question}
    (hall : ∀ pairs : Finset Pair, pairs.Nonempty → ∀ summands : Finset (ZMod 97),
      summands.Nonempty → 96 * (97 - #summands) ≤ #pairs →
        ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ Ω)
    {pairs : Finset Pair} (nonempty : pairs.Nonempty) (missing : nbhd Ω pairs ≠ univ) :
    ∑ _pair ∈ pairs, (97 : ℝ) + 97 ≤ ∑ _summand ∈ nbhd Ω pairs, (9312 : ℝ) := by
  have small : #pairs < 96 * #(nbhd Ω pairs) := by
    by_contra! large
    have count := card_compl (nbhd Ω pairs)
    have bound := card_le_univ (nbhd Ω pairs)
    rw [ZMod.card] at count bound
    obtain ⟨pair, pair_mem, summand, summand_mem, seen⟩ := hall pairs nonempty (nbhd Ω pairs)ᶜ
      (ne_empty_iff_nonempty.mp fun empty => missing ((compl_eq_empty_iff _).mp empty))
      (by omega)
    exact mem_compl.mp summand_mem (mem_nbhd.mpr ⟨pair, pair_mem, seen⟩)
  have small_real : (#pairs : ℝ) + 1 ≤ 96 * #(nbhd Ω pairs) := by exact_mod_cast small
  rw [sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul]
  linarith

/-- With one hidden question `((0, 1), 0)`, the pair `(0, 1)` misses the summand `0`. -/
example := mass_add_slack_le (exists_mem_of_one_hidden ((0, 1), 0)) (singleton_nonempty (0, 1))
  fun full => by simpa [mem_nbhd] using full.ge (mem_univ 0)

/-- **Small holes give a plan with mass on every seen question** (supply–demand theorem,
`review/flat_spectrum.md`, Theorem F, item 3): if every nonempty `R × J` with
`96 (97 − #J) ≤ #R` contains a seen question, some transport plan between the uniform masses has
at least `1 / 9312` on every seen question. -/
theorem exists_isTransportPlan_ge_of_forall_exists_mem {Ω : Set Question}
    (hall : ∀ pairs : Finset Pair, pairs.Nonempty → ∀ summands : Finset (ZMod 97),
      summands.Nonempty → 96 * (97 - #summands) ≤ #pairs →
        ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ Ω) :
    ∃ plan : Pair → ZMod 97 → ℝ, IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan ∧
      ∀ pair summand, (pair, summand) ∈ Ω → 1 / 9312 ≤ plan pair summand := by
  refine exists_isTransportPlan_ge (by norm_num) (fun _ => ?_) (fun _ => ?_) ?_
    fun pairs nonempty missing => ?_
  · rw [ZMod.card]
    norm_num
  · rw [card_pair]
    norm_num
  · rw [sum_const, sum_const, card_univ, card_univ, card_pair, ZMod.card]
    norm_num
  · refine le_trans (le_of_eq ?_) (mass_add_slack_le hall nonempty missing)
    rw [card_pair, ZMod.card]
    norm_num

example := exists_isTransportPlan_ge_of_forall_exists_mem (exists_mem_of_one_hidden ((0, 1), 0))

/-- **Small holes make a set of questions learnable** (supply–demand theorem,
`review/flat_spectrum.md`, Theorem F, item 3): if every nonempty set of pairs `R` and every
nonempty set of summands `J` with `96 (97 − #J) ≤ #R` have a seen question in `R × J`, then `Ω`
is learnable. The plan of `exists_isTransportPlan_ge_of_forall_exists_mem` is positive on exactly
the seen questions, and these connect all pairs and summands by `StrictHall.connected`. -/
theorem learnable_of_forall_exists_mem {Ω : Set Question}
    (hall : ∀ pairs : Finset Pair, pairs.Nonempty → ∀ summands : Finset (ZMod 97),
      summands.Nonempty → 96 * (97 - #summands) ≤ #pairs →
        ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ Ω) :
    Learnable Ω := by
  obtain ⟨plan, isPlan, positive⟩ := exists_isTransportPlan_ge_of_forall_exists_mem hall
  refine ⟨plan, isPlan, ?_⟩
  have support : {cell : Question | 0 < plan cell.1 cell.2} = Ω := by
    ext cell
    refine ⟨fun (mass : 0 < plan cell.1 cell.2) => ?_, fun seen =>
      lt_of_lt_of_le (by norm_num) (positive cell.1 cell.2 seen)⟩
    by_contra hidden
    exact mass.ne' (isPlan.2.1 cell.1 cell.2 hidden)
  rw [support]
  refine StrictHall.connected (rowMass := fun _ => 97) (columnMass := fun _ => 9312)
    (fun pairs nonempty missing => ?_) (fun _ => by norm_num) (fun _ => by norm_num) isPlan.sum_eq
  linarith [mass_add_slack_le hall nonempty missing]

/-- Every set that hides one question is learnable. -/
example (hidden : Question) : Learnable ({hidden}ᶜ : Set Question) :=
  learnable_of_forall_exists_mem (exists_mem_of_one_hidden hidden)

/-- **The strict Hall condition is sufficient**, for a finite set of questions such as a random
split. -/
theorem learnable_coe_of_forall_exists_mem {Ω : Finset Question}
    (hall : ∀ pairs : Finset Pair, pairs.Nonempty → ∀ summands : Finset (ZMod 97),
      summands.Nonempty → 96 * (97 - #summands) ≤ #pairs →
        ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ Ω) :
    Learnable (Ω : Set Question) :=
  learnable_of_forall_exists_mem hall

example (hidden : Question) : Learnable (({hidden}ᶜ : Finset Question) : Set Question) :=
  learnable_coe_of_forall_exists_mem (by simpa using exists_mem_of_one_hidden hidden)

/-- **A set of questions is learnable exactly when its holes are small**: the condition of
`learnable_of_forall_exists_mem` is also necessary, so it cannot be relaxed by a single pair.
A hole `R × J` with `96 (97 − #J) ≤ #R` leaves for `R` at most `97 − #J` summands, whose mass
`9312 (97 − #J)` does not exceed the mass `97 #R`, against `strictHall_of_connected`. -/
theorem learnable_iff_forall_exists_mem {Ω : Set Question} :
    Learnable Ω ↔ ∀ pairs : Finset Pair, pairs.Nonempty → ∀ summands : Finset (ZMod 97),
      summands.Nonempty → 96 * (97 - #summands) ≤ #pairs →
        ∃ pair ∈ pairs, ∃ summand ∈ summands, (pair, summand) ∈ Ω := by
  refine ⟨fun ⟨plan, isPlan, connected⟩ pairs nonempty summands summands_nonempty large => ?_,
    learnable_of_forall_exists_mem⟩
  by_contra! hole
  have avoid : nbhd Ω pairs ⊆ summandsᶜ := fun summand member => by
    obtain ⟨pair, pair_mem, seen⟩ := mem_nbhd.mp member
    exact mem_compl.mpr fun summand_mem => hole pair pair_mem summand summand_mem seen
  obtain ⟨summand, summand_mem⟩ := summands_nonempty
  have strict := strictHall_of_connected isPlan connected pairs nonempty fun full =>
    mem_compl.mp (avoid (full ▸ mem_univ summand)) summand_mem
  have count := card_le_card avoid
  rw [card_compl, ZMod.card] at count
  have enough : 96 * #(nbhd Ω pairs) ≤ #pairs := (Nat.mul_le_mul_left 96 count).trans large
  have enough_real : (96 : ℝ) * #(nbhd Ω pairs) ≤ #pairs := by exact_mod_cast enough
  rw [sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul] at strict
  linarith

example := learnable_iff_forall_exists_mem.mp
  (learnable_of_forall_exists_mem (exists_mem_of_one_hidden ((0, 1), 0)))

end Transformer.Grokking.FlatSpectrum.DivisionSum
