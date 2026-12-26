module

public import Transformer.TwoBases.TableAtRest.Pass
public import Transformer.TwoBases.TablePrice.SunkPrice

/-!
# A clock and a table side by side in one layer

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 3, for the layers of product
units of `TablePrice`.

* `mix`: the units of two layers side by side, the first with the part `share` of its scores and the
  second with the rest. The three functions of each unit are multiplied by the cube root of the part.
* `scores_mix`, `leads_mix`: the scores are the mean of the two, so a pair at which both lead by `1`
  or more is led by `1` or more at every share.
* `decay_mix`: the weight decay is `passDecay` of the two.
* `mix_pass`: so on the way from a table to a clock beside it, with the leads held, the weight decay
  rises up to `turnShare` and falls from there on.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*}

/-- The units of two layers side by side, with the part `share` of the scores of the first and the
rest of those of the second. -/
noncomputable def mix (clock table : Layer G) (share : ℝ) : Layer G :=
  .ofUnits (k := Fin clock.width ⊕ Fin table.width)
    (Sum.elim (fun j x => ((share ^ (1 / 3 : ℝ) : ℝ) : ℂ) * clock.left j x)
      fun j x => (((1 - share) ^ (1 / 3 : ℝ) : ℝ) : ℂ) * table.left j x)
    (Sum.elim (fun j x => ((share ^ (1 / 3 : ℝ) : ℝ) : ℂ) * clock.right j x)
      fun j x => (((1 - share) ^ (1 / 3 : ℝ) : ℝ) : ℂ) * table.right j x)
    (Sum.elim (fun j x => ((share ^ (1 / 3 : ℝ) : ℝ) : ℂ) * clock.out j x)
      fun j x => (((1 - share) ^ (1 / 3 : ℝ) : ℝ) : ℂ) * table.out j x)

/-- Three cube roots multiply to the number. -/
lemma cast_cube_root {value : ℝ} (nonneg : 0 ≤ value) :
    ((value ^ (1 / 3 : ℝ) : ℝ) : ℂ) ^ 3 = value := by
  rw [← Complex.ofReal_pow, rpow_third_cube nonneg]

/-- The scores of the two add up with their parts. -/
lemma scores_mix (clock table : Layer G) {share : ℝ} (low : 0 ≤ share) (high : share ≤ 1)
    (x c q : G) : (mix clock table share).scores x c q =
      share * clock.scores x c q + ((1 - share : ℝ) : ℂ) * table.scores x c q := by
  rw [mix, Layer.scores_ofUnits, Fintype.sum_sum_type, ← cast_cube_root low,
    ← cast_cube_root (sub_nonneg.mpr high), Layer.scores, Layer.scores, unitScores, unitScores,
    mul_sum, mul_sum]
  simp only [Sum.elim_inl, Sum.elim_inr]
  exact congrArg₂ _ (sum_congr rfl fun j _ => by ring) (sum_congr rfl fun j _ => by ring)

/-- Real weights stay real. -/
lemma isReal_mix {clock table : Layer G} (clock_real : clock.IsReal) (table_real : table.IsReal)
    (share : ℝ) : (mix clock table share).IsReal := fun j x => by
  simp only [mix, Layer.ofUnits]
  generalize (Fintype.equivFin (Fin clock.width ⊕ Fin table.width)).symm j = unit
  rcases unit with unit | unit
  · obtain ⟨left, right, out⟩ := clock_real unit x
    simp [left, right, out]
  · obtain ⟨left, right, out⟩ := table_real unit x
    simp [left, right, out]

/-- **The lead is held on the whole way**: where both layers lead by `1`, so do the two side by
side, at every share. -/
lemma leads_mix [AddCommGroup G] {clock table : Layer G} {seen : Finset (G × G)}
    (clock_leads : clock.Leads seen) (table_leads : table.Leads seen) {share : ℝ} (low : 0 ≤ share)
    (high : share ≤ 1) : (mix clock table share).Leads seen := fun pair member answer wrong => by
  have first := mul_le_mul_of_nonneg_left (clock_leads pair member answer wrong) low
  have second := mul_le_mul_of_nonneg_left (table_leads pair member answer wrong)
    (sub_nonneg.mpr high)
  rw [scores_mix clock table low high, scores_mix clock table low high]
  simp only [Complex.add_re, Complex.re_ofReal_mul]
  linarith

variable [Fintype G]

/-- What leads at every pair leads at the seen ones. -/
lemma leads_of_univ [AddCommGroup G] {layer : Layer G} (leads : layer.Leads univ)
    (seen : Finset (G × G)) : layer.Leads seen := fun pair _ => leads pair (mem_univ pair)

/-- **The weight decay of the two side by side.** -/
lemma decay_mix (clock table : Layer G) {share : ℝ} (low : 0 ≤ share) (high : share ≤ 1) :
    (mix clock table share).decay = passDecay clock.decay table.decay share := by
  have square : ∀ {value : ℝ}, 0 ≤ value → (value ^ (1 / 3 : ℝ)) ^ 2 = value ^ (2 / 3 : ℝ) :=
    fun nonneg => by
      rw [← Real.rpow_natCast, ← Real.rpow_mul nonneg]
      norm_num
  have root := Real.rpow_nonneg low (1 / 3)
  have rest := Real.rpow_nonneg (sub_nonneg.mpr high) (1 / 3)
  rw [mix, Layer.decay_ofUnits, weightDecay, Fintype.sum_sum_type]
  simp only [Sum.elim_inl, Sum.elim_inr, Layer.smul_size _ root, Layer.smul_size _ rest, mul_pow,
    square low, square (sub_nonneg.mpr high), ← mul_add, ← mul_sum]
  rfl

/-- **The way from a table to a clock beside it goes uphill first.** Two layers lead by `1` or more at
the seen pairs. Side by side they do so whatever part `share` of the scores the first has. Up to the
part `C³ / (C³ + T³)`, where `C` and `T` are the weight decays of the first and the second, the weight
decay rises, there it is `(C³ + T³) ^ (1/3)`, and from there on it falls all the way to `C`. If both
lead by the same number, a part of the scores is that part of the lead.

It compares the weight decay on one way, on which both layers keep their shape. It says nothing of
ways on which the units of the table change theirs (`TurnTable.lean`), or of the loss, and `C` and `T`
are those of the two layers at hand, not the least ones of their kind. The example is in
`ShareNumbers.lean`. -/
theorem mix_pass [AddCommGroup G] {clock table : Layer G} {seen : Finset (G × G)}
    (clock_leads : clock.Leads seen) (table_leads : table.Leads seen) (clock_pos : 0 < clock.decay)
    (table_pos : 0 < table.decay) :
    (∀ share ∈ Set.Icc (0 : ℝ) 1, (mix clock table share).Leads seen) ∧
      StrictMonoOn (fun share => (mix clock table share).decay)
        (Set.Icc 0 (turnShare clock.decay table.decay)) ∧
      StrictAntiOn (fun share => (mix clock table share).decay)
        (Set.Icc (turnShare clock.decay table.decay) 1) ∧
      (mix clock table (turnShare clock.decay table.decay)).decay =
        (clock.decay ^ 3 + table.decay ^ 3) ^ (1 / 3 : ℝ) := by
  obtain ⟨low, high⟩ := turnShare_mem clock_pos table_pos
  refine ⟨fun share inside => leads_mix clock_leads table_leads inside.1 inside.2, ?_, ?_, ?_⟩
  · exact (strictMonoOn_passDecay clock_pos table_pos).congr fun share inside =>
      (decay_mix clock table inside.1 (inside.2.trans high.le)).symm
  · exact (strictAntiOn_passDecay clock_pos table_pos).congr fun share inside =>
      (decay_mix clock table (low.le.trans inside.1) inside.2).symm
  · rw [decay_mix clock table low.le high.le, passDecay_turnShare clock_pos table_pos]

end Transformer.TwoBases.TableAtRest
