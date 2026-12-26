module

public import Transformer.TwoBases.TableAtRest.PassLayers
public import Transformer.TwoBases.TablePrice.DecayNumbers

/-!
# The least share of the clock, in numbers

Source: `experiments/capri_milli_convergence/task.md`: the modulus 97 with 500 of the 9,409 pairs
`(x, c)` hidden whole. The clock is that of the eight waves `8 ^ i` with real weights
(`exists_real_clock_of_waves`), whose weight decay is the least known here. Whether some clock has
less is open, and a cheaper one would have a smaller share to pass.

* `onePair_share`: beside the cheapest table with one unit for each of the 8,909 seen pairs the turn
  is at a share of `1.04 · 10⁻⁴` of the lead, and the pass is less than `4 · 10⁻⁵` of the weight
  decay high.
* `silent_share`: beside the layer of `exists_same_scores_decay`, which has the same scores for less
  than a sixth, the turn is at `2.7` percent.

The coefficient of the weight decay is in none of these numbers. In the experiment it sets the time:
the block that is behind falls by the factor `e` in `1 / (rate · decay)` updates or faster
(`IsRace.table_le`), if AdamW's decay did what the decay does here.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **The clock of eight waves** with real weights, and the cube of its weight decay. -/
lemma exists_eight_clock : ∃ clock : Layer (ZMod 97), clock.Leads univ ∧ clock.IsClock ∧
    clock.IsReal ∧ 0 < clock.decay ∧
      clock.decay ^ 3 = 27 * (24576 * (97 / 2) ^ 3 / (6207 / 1000) ^ 2) := by
  obtain ⟨clock, leads, is_clock, real, decay⟩ := exists_real_clock_of_waves
    (waves := eightWaves) odd_card eightWaves_ne_zero (by norm_num) eightWaves_gap
  refine ⟨clock, leads, is_clock, real, ?_, ?_⟩
  · rw [decay, cast_card_97, Fintype.card_fin]
    positivity
  · have square : (√(97 / 2 : ℝ) ^ 3) ^ 2 = (97 / 2) ^ 3 := by
      rw [← pow_mul, mul_comm, pow_mul, Real.sq_sqrt (by norm_num)]
    rw [decay, cast_card_97, Fintype.card_fin, mul_pow, mul_pow _ (_ ^ (2 / 3 : ℝ)),
      rpow_two_thirds_cube (by positivity), div_pow, mul_pow (4 / 3 : ℝ), square]
    norm_num

/-- The turn between two numbers, by the cubes. -/
lemma turnShare_between {clockDecay tableDecay low high : ℝ} (clock_pos : 0 < clockDecay)
    (table_pos : 0 < tableDecay)
    (above : low * (clockDecay ^ 3 + tableDecay ^ 3) < clockDecay ^ 3)
    (below : clockDecay ^ 3 < high * (clockDecay ^ 3 + tableDecay ^ 3)) :
    low < turnShare clockDecay tableDecay ∧ turnShare clockDecay tableDecay < high :=
  ⟨(lt_div_iff₀ (by positivity)).mpr above, (div_lt_iff₀ (by positivity)).mpr below⟩

variable {seen : Finset (ZMod 97 × ZMod 97)}

/-- **The least share beside a table of one unit for each pair.** Of the 9,409 pairs any 8,909 are
seen. Some table with real weights leads by `1` at them with units that read one pair each, at the
least weight decay of its kind. Beside it the clock of eight waves passes the turn at a share of the
lead between `1.039` and `1.040` in ten thousand. Up to there the weight decay grows by less than
`4` in a hundred thousand of the table's.

It is about these two layers side by side. A table made of other units has another share
(`silent_share`), and the table of the recorded networks is no layer of this kind. -/
theorem onePair_share (count : #seen = 8909) :
    ∃ clock table : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      table.IsReal ∧ table.ReadsOnePair ∧ table.Leads seen ∧
      (∀ other : Layer (ZMod 97), other.Leads seen → other.ReadsOnePair →
        table.decay ≤ other.decay) ∧
      1039 / 10000000 < turnShare clock.decay table.decay ∧
      turnShare clock.decay table.decay < 1040 / 10000000 ∧
      (mix clock table (turnShare clock.decay table.decay)).decay <
        (1 + 4 / 100000) * table.decay := by
  obtain ⟨clock, clock_leads, is_clock, clock_real, clock_pos, clock_cube⟩ := exists_eight_clock
  obtain ⟨table, leads, one_pair, real, decay⟩ := exists_onePair_decay_eq seen
  have least := (isLeast_decay_readsOnePair seen).2
  rw [← decay] at least
  have table_pos : 0 < table.decay := by
    rw [decay, cast_card_97, count]
    exact mul_pos three_pos (mul_pos (Real.rpow_pos_of_pos (by norm_num) _) (by norm_num))
  have table_cube : table.decay ^ 3 = 27 * (96 / 97 * 8909 ^ 3) := by
    rw [decay, mul_pow, cast_card_97, table_decay_cube, count]
    norm_num
  obtain ⟨low, high⟩ := turnShare_between (low := 1039 / 10000000) (high := 1040 / 10000000)
    clock_pos table_pos (by rw [clock_cube, table_cube]; norm_num)
    (by rw [clock_cube, table_cube]; norm_num)
  refine ⟨clock, table, clock_real, is_clock, clock_leads, real, one_pair, leads,
    fun other h one => least ⟨other, ⟨h, one⟩, rfl⟩, low, high, ?_⟩
  have height := (mix_pass (leads_of_univ clock_leads seen) leads clock_pos table_pos).2.2.2
  rw [height]
  refine lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_
  rw [rpow_third_cube (by positivity), mul_pow, clock_cube, table_cube]
  norm_num

/-- Two cube roots in numbers. -/
lemma cube_root_numbers : 4594 / 1000 < (97 : ℝ) ^ (1 / 3 : ℝ) ∧
    (97 : ℝ) ^ (1 / 3 : ℝ) < 4595 / 1000 ∧ 9965 / 10000 < (1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) ∧
      (1 - 1 / 97 : ℝ) ^ (1 / 3 : ℝ) < 9966 / 10000 := by
  have cube : ∀ {value : ℝ}, 0 ≤ value → (value ^ (1 / 3 : ℝ)) ^ 3 = value := rpow_third_cube
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    refine lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_ <;> rw [cube (by norm_num)] <;> norm_num

/-- **The least share beside the cheapest known layer that is silent at the hidden pairs.** It is the
clock of all waves with one unit for each of the 500 hidden pairs that takes their scores away, with
real weights. Its scores are those of the table of one unit for each seen pair. Beside it the turn
is at a share between `2.6` and `2.7` percent of the lead.

That no silent layer has less weight decay is not known. One that had would have a larger share to
pass, at most a half if it is no cheaper than the clock. -/
theorem silent_share (count : #seen = 8909) :
    ∃ clock table : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      table.IsReal ∧ table.Leads seen ∧
      (∀ x c q, table.scores x c q = (tableLayer seen).scores x c q) ∧
      26 / 1000 < turnShare clock.decay table.decay ∧
      turnShare clock.decay table.decay < 27 / 1000 := by
  obtain ⟨clock, clock_leads, is_clock, clock_real, clock_pos, clock_cube⟩ := exists_eight_clock
  obtain ⟨table, real, same, decay⟩ := exists_same_scores_decay odd_card seen
  rw [cast_card_97, card_hidden, count] at decay
  obtain ⟨root_low, root_high, part_low, part_high⟩ := cube_root_numbers
  push_cast at decay
  have low : 4140 < table.decay := by rw [decay]; linarith
  have high : table.decay < 4142 := by rw [decay]; linarith
  have cube_low := pow_lt_pow_left₀ low (by norm_num) three_ne_zero
  have cube_high := pow_lt_pow_left₀ high (by linarith) three_ne_zero
  obtain ⟨above, below⟩ := turnShare_between (low := 26 / 1000) (high := 27 / 1000) clock_pos
    (by linarith : 0 < table.decay)
    (by rw [clock_cube]; norm_num at cube_high ⊢; linarith)
    (by rw [clock_cube]; norm_num at cube_low ⊢; linarith)
  exact ⟨clock, table, clock_real, is_clock, clock_leads, real,
    (leads_tableLayer seen).of_scores_eq same, same, above, below⟩

/-! The witness: the split of the recorded seed 4. -/

example := onePair_share (recorded_card 4)

example := silent_share (recorded_card 4)

end Transformer.TwoBases.TableAtRest
