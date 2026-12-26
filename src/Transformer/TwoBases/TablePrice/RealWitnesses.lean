module

public import Transformer.TwoBases.TablePrice.RecordedReal
public import Transformer.TwoBases.TablePrice.WrongWinner

/-!
# Witnesses for the theorems behind the price with real weights

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The theorems that
`RecordedReal.lean` rests on ask for balanced extra weights that a unit hardly sees, for tables with
small powers and for characters that are not trivial. The weights of the recorded split of seed 4
have all of it, and each theorem is used here on them, with the label of one value for a function.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

/-! ## The bound for a unit -/

/-- The weights of seed 4 are balanced. -/
lemma balanced4 : IsBalanced (extraWeight rows4 lists4) := isBalanced_extraWeight certified4

/-- A unit hardly sees the weights of seed 4. -/
lemma faint4 : IsFaint (extraWeight rows4 lists4) 7.67 4.71 3.84 :=
  isFaint_extraWeight certified4 (by norm_num)

/-- A label is real. -/
lemma label_real (place other : ZMod 97) : ((Pi.single place 1 : ZMod 97 → ℂ) other).im = 0 := by
  rw [Pi.single_apply]
  split_ifs <;> simp

/-- Some character is not trivial, and neither it nor its double is its own opposite. -/
lemma exists_character : ∃ character : AddChar (ZMod 97) ℂ, character ≠ 0 ∧
    -character ≠ character ∧ character + character ≠ 0 := by
  have : Nontrivial (AddChar (ZMod 97) ℂ) := Fintype.one_lt_card_iff_nontrivial.mp (by
    rw [AddChar.card_eq, ZMod.card]
    norm_num)
  obtain ⟨character, nontrivial⟩ := exists_ne (0 : AddChar (ZMod 97) ℂ)
  exact ⟨character, nontrivial, neg_ne_of_odd odd_card nontrivial,
    double_ne_of_odd odd_card nontrivial⟩

example : ∃ character : AddChar (ZMod 97) ℂ, character ≠ 0 ∧
    ‖weighedPairing (extraWeight rows4 lists4)
      (fun x => (Pi.single 0 1 : ZMod 97 → ℂ) x * character x)
      (fun c => (Pi.single 1 1 : ZMod 97 → ℂ) c * character c) 1‖ ≤
        7.67 * (1 - ‖transform (Pi.single 0 1) character‖ * ‖transform (Pi.single 1 1) character‖ /
          Fintype.card (ZMod 97)) := by
  obtain ⟨character, nontrivial, other, double⟩ := exists_character
  have := norm_shifted_pairing_le balanced4 faint4 (Pi.single 0 1) (Pi.single 1 1) other double
  have := size_meeting_le balanced4 faint4 (label_real 0) (label_real 1) other double
  exact ⟨character, nontrivial, norm_shifted_pairing_le_share balanced4 faint4 (by norm_num)
    (size_single 0) (size_single 1) character⟩

example := size_centered_meeting_sq_le (mean := 8684 / 9409) (by norm_num)
  (extraWeight rows4 lists4) (Pi.single 0 1) (Pi.single 1 1)

example :=
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  size_centered_meeting_le odd_card balanced4 faint4 (mean := 8684 / 9409)
    (bound := 6.539) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by rw [cast_card_97]; norm_num) (by norm_num)
    (by rw [cast_card_97]; exact hasRoom_recorded) (label_real 0) (label_real 1) (size_single 0)
    (size_single 1)

example :=
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  re_pairing_real_le odd_card balanced4 faint4 (mean := 8684 / 9409) (bound := 6.539) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by rw [cast_card_97]; norm_num) (by norm_num)
    (by rw [cast_card_97]; exact hasRoom_recorded) (label_real 0) (label_real 1) (Pi.single 1 1)

/-- With the weight one on all pairs two lines share all five answers. -/
example := size_meeting_le_of_overlap (G := ZMod 5) (weight := fun _ => 1) (rows := 5)
  (columns := 5) (top := 1) (bound := 5 / 2) (by simp) (by simp) (by norm_num) (by norm_num)
  (by simp) (by norm_num) (by norm_num) (Pi.single 0 1) (Pi.single 1 1)

example := size_meeting_sq_le_unit (G := ZMod 5) (weight := fun _ => 1) (rows := 5)
  (columns := 5) (top := 1) (by simp) (by simp) (by norm_num) (by norm_num) (by simp)
  (size_single 0) (size_single 1)

/-! ## The arithmetic of the kernel -/

/-- The power of a checked table is small. -/
lemma Certified.small {rows share : ℕ} {lists : Lists} (certified : Certified rows lists share) :
    powerExcess (entry rows lists) ≤ 97 * 7216703000 ^ 16 :=
  Nat.le_of_ble_eq_true certified.norm

example := meet_eq (slot := 12) (most := 6) (first := fun place => place % 7)
  (second := fun place => place % 5) (fun place => by omega) (fun place => by omega) (by norm_num)

example := powerExcess_eq (entry_le rows4 lists4)

example := size_table_le (limit := 7216703000) (entry_le rows4 lists4)
  certified4.small (sum_centered (Pi.single 0 1))

example := waveTotal_eq 1 (entry_le rows4 lists4)

example := square_le_of_overlaps
  (fun row place => distance_le (answerEntry_le rows4 lists4 row place)) certified4.answer_share
  (show (0 : ZMod 97) ≠ 1 by decide)

example : ∃ character : AddChar (ZMod 97) ℂ, character ≠ 0 ∧
    size (fun c : ZMod 97 =>
      ∑ x : ZMod 97, (entry rows4 lists4 x.val c.val : ℂ) * character x) ^ 2 ≤ waveTotal
        (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) (entry rows4 lists4) := by
  obtain ⟨character, nontrivial, -⟩ := exists_character
  exact ⟨character, nontrivial, size_wave_sq_le (entry_le rows4 lists4) _ nontrivial⟩

/-! ## The weights of the pairs -/

/-- There are 8,909 seen pairs. -/
example : #(recordedSeen 4) = 8909 ∧
    ∀ pair ∈ recordedSeen 4, 0 ≤ 8684 / 9409 - extraWeight rows4 lists4 pair :=
  ⟨recorded_card 4, fun _ => weight_seen certified4 rfl⟩

/-- There are 500 hidden ones. -/
example : #(recordedSeen 4)ᶜ = 500 ∧ ∀ pair ∉ recordedSeen 4,
    |8684 / 9409 - extraWeight rows4 lists4 pair + 9 / 20| ≤ 1 / 50000 :=
  ⟨(recorded_spread 4).1, fun _ => weight_hidden certified4 rfl⟩

/-! ## The price -/

example := recorded_real_card_le (leads_tableLayer (recordedSeen 4)) (isReal_tableLayer _)

end Transformer.TwoBases.TablePrice
