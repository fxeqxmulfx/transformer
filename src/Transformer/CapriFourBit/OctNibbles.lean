module

public import Transformer.CapriFourBit.HashWords
public import Transformer.CapriFourBit.RoundingCoins

/-!
# Eight four-bit draws from one hash word

Capri NVFP4 experiment, `experiments/rotate90_analytic/README.md`, “Does a
four-bit draw pay with eight coordinates per thread?”. The trainer's default
backward rounding, `--rounding-coins=4x8`, encodes with `cover_pack8` on SM120a
and with `covering_sr` elsewhere. One thread covers eight coordinates and
hashes one 32-bit word; coordinate `m` of the eight takes the `m`-th nibble
from the top, and its rank `a` gives the variate `a / 16`.

Three facts are proved in the finite uniform-word model of `HashWords`. With
eight coordinates per thread, `w` words reach every combination of `k`-bit
ranks exactly when `k ≤ 4 * w`, so four bits is the widest draw served by one
hash. The nibbles of one word cover every combination of eight four-bit ranks
once. Consequently the eight upper-endpoint decisions are independent, each
with the probability of the fixed four-bit comparator of `RoundingCoins`;
`RoundingCoins.fixed_mean_error` bounds the error of its mean. The GPU time
of a hash is measured in the experiment, not assumed here.
-/

@[expose] public section
namespace Transformer.CapriFourBit

/-- `cover_pack8`, eight coordinates per thread: `w` hash words reach every
combination of eight `k`-bit ranks exactly when `k ≤ 4 * w`. -/
theorem oct_hash_words {k w : ℕ} :
    (∃ draw : HashWords w → Ranks 8 k, Function.Surjective draw) ↔ k ≤ 4 * w := by
  constructor
  · rintro ⟨draw, h⟩
    have := hash_bits_needed draw h
    omega
  · intro h
    exact hash_bits_suffice (by omega)

/-- Four bits is the widest draw for which one hash serves eight coordinates. -/
theorem oct_one_word_iff {k : ℕ} :
    (∃ draw : HashWords 1 → Ranks 8 k, Function.Surjective draw) ↔ k ≤ 4 := by
  rw [oct_hash_words, mul_one]

/-- The `4x8` draw of `cover_pack8`, of `covering_sr` and of the `oct4` arm of
`tools/nvfp4_sass/oct-draws.sh`. Coordinate `m` takes bits `31 - 4m` down to
`28 - 4m` of the word. -/
def octDraw (x : HashWords 1) : Ranks 8 4 :=
  fun m => ⟨(x 0).val / 2 ^ (28 - 4 * m.val) % 16, by
    have := Nat.mod_lt ((x 0).val / 2 ^ (28 - 4 * m.val)) (show 16 > 0 by norm_num)
    norm_num
    exact this⟩

/-- The same nibbles, read as the base-16 digits of the word with the
highest digit first. -/
def octDigits : HashWords 1 ≃ Ranks 8 4 :=
  (Equiv.funUnique (Fin 1) _).trans <| (finCongr (by norm_num)).trans <|
    finFunctionFinEquiv.symm.trans (Equiv.arrowCongr Fin.revPerm (Equiv.refl _))

theorem octDigits_eq_octDraw : ⇑octDigits = octDraw := by
  funext x m
  apply Fin.ext
  have h : ((2 : ℕ) ^ 4) ^ (8 - (m.val + 1)) = 2 ^ (28 - 4 * m.val) := by
    rw [← pow_mul]
    congr 1
    omega
  simp only [octDigits, octDraw, Equiv.trans_apply, Equiv.arrowCongr_apply, Equiv.funUnique_apply,
    finCongr_apply, Fin.revPerm_symm, Fin.revPerm_apply, Function.comp_apply, Equiv.refl_apply]
  rw [finFunctionFinEquiv_symm_apply_val, Fin.val_rev, Fin.val_cast, h]
  rfl

/-- The nibbles of one word cover every combination of eight four-bit ranks
exactly once. -/
theorem octDraw_bijective : Function.Bijective octDraw :=
  octDigits_eq_octDraw ▸ octDigits.bijective

/-- Under a uniform word the eight nibbles are independent: the words whose
nibbles satisfy one condition per coordinate number the product of the counts
of the single conditions. -/
theorem octDraw_card_pi (P : Fin 8 → Fin (2 ^ 4) → Prop) [∀ m, DecidablePred (P m)] :
    (Finset.univ.filter fun x : HashWords 1 => ∀ m, P m (octDraw x m)).card =
      ∏ m, (Finset.univ.filter (P m)).card := by
  -- Count through subtypes: a hypothesis `x ∈ univ` over 2³² words would be unfolded by linters.
  rw [← Fintype.card_subtype, Fintype.card_congr
      ((Equiv.ofBijective octDraw octDraw_bijective).subtypeEquiv
        (p := fun x => ∀ m, P m (octDraw x m)) (q := fun r => ∀ m, P m (r m)) fun _ => Iff.rfl),
    Fintype.card_congr Equiv.subtypePiEquivPi, Fintype.card_pi]
  exact Finset.prod_congr rfl fun m _ => Fintype.card_subtype (P m)

/-- The default `4x8` rounding. Coordinate `m` selects its upper endpoint when
its nibble, scaled to 24 bits, lies below the cutoff `cut m` of the 24-bit
reference comparator (`RoundingCoins.reference_high_count`). All eight do so on
the product of the counts of `RoundingCoins.fixed_high_count`: independently,
each with the probability of the fixed four-bit comparator. -/
theorem octDraw_high_count (cut : Fin 8 → ℕ) (hc : ∀ m, cut m ≤ 16777216) :
    (Finset.univ.filter fun x : HashWords 1 =>
      ∀ m, (octDraw x m).val * 1048576 < cut m).card =
      ∏ m, (cut m + 1048575) / 1048576 := by
  rw [octDraw_card_pi fun m a => a.val * 1048576 < cut m]
  refine Finset.prod_congr rfl fun m _ => ?_
  have hm := hc m
  rw [Finset.filter_congr (q := fun a : Fin (2 ^ 4) => a.val < (cut m + 1048575) / 1048576)
      fun a _ => by omega,
    Fin.card_filter_val_lt, min_eq_right (by norm_num; omega)]

/-- One coordinate of the `4x8` draw selects its upper endpoint on exactly as
many words as the fixed four-bit comparator selects nibbles, scaled by the
2²⁸ words per nibble. Its probability is that comparator's, so
`RoundingCoins.fixed_mean_error` bounds the error of its mean. -/
theorem octDraw_marginal (m : Fin 8) (cut : ℕ) (hc : cut ≤ 16777216) :
    (Finset.univ.filter fun x : HashWords 1 => (octDraw x m).val * 1048576 < cut).card =
      (cut + 1048575) / 1048576 * 2 ^ 28 := by
  -- The other seven coordinates get cutoff 2²⁴, which every nibble passes.
  let cuts := Function.update (fun _ : Fin 8 => 16777216) m cut
  have same : ∀ x : HashWords 1, (octDraw x m).val * 1048576 < cut ↔
      ∀ m', (octDraw x m').val * 1048576 < cuts m' := by
    intro x
    constructor
    · intro h m'
      by_cases e : m' = m
      · subst e
        simpa [cuts] using h
      · have : (octDraw x m').val < 16 := (octDraw x m').isLt
        simp only [cuts, Function.update_of_ne e]
        clear h
        generalize (octDraw x m').val = a at this ⊢
        omega
    · intro h
      simpa [cuts] using h m
  have bounded : ∀ m', cuts m' ≤ 16777216 := by
    intro m'
    by_cases e : m' = m
    · subst e
      simpa [cuts] using hc
    · simp [cuts, Function.update_of_ne e]
  rw [← Fintype.card_subtype, Fintype.card_congr (Equiv.subtypeEquivRight same),
    Fintype.card_subtype, octDraw_high_count cuts bounded,
    Fintype.prod_eq_mul_prod_compl m]
  have rest : ∀ m' ∈ ({m}ᶜ : Finset (Fin 8)), (cuts m' + 1048575) / 1048576 = 16 := by
    intro m' hm'
    have e : m' ≠ m := by simpa using hm'
    simp [cuts, Function.update_of_ne e]
  rw [Finset.prod_congr rfl rest, Finset.prod_const, Finset.card_compl]
  simp [cuts]

/-- The 24-bit draw of the `oct24` arm hashes once per coordinate. Eight
24-bit ranks need six words, so no layout of eight coordinates per thread
brings 24-bit draws down to one hash. -/
example : (∃ draw : HashWords 6 → Ranks 8 24, Function.Surjective draw) ∧
    ¬ ∃ draw : HashWords 5 → Ranks 8 24, Function.Surjective draw := by
  rw [oct_hash_words, oct_hash_words]
  norm_num

example : (∃ draw : HashWords 1 → Ranks 8 4, Function.Surjective draw) ∧
    ¬ ∃ draw : HashWords 1 → Ranks 8 5, Function.Surjective draw := by
  rw [oct_one_word_iff, oct_one_word_iff]
  norm_num

example : 8 * 4 ≤ 32 * 1 := hash_bits_needed octDraw octDraw_bijective.surjective

/-- The first nibble is zero on 2²⁸ words, a sixteenth of them, whatever the
other seven nibbles are. -/
example : (Finset.univ.filter fun x : HashWords 1 =>
    ∀ m, (octDraw x m).val < (![1, 16, 16, 16, 16, 16, 16, 16] : Fin 8 → ℕ) m).card =
      2 ^ 28 := by
  rw [octDraw_card_pi fun m a => a.val < (![1, 16, 16, 16, 16, 16, 16, 16] : Fin 8 → ℕ) m]
  simp only [Fin.prod_univ_eight, Fin.card_filter_val_lt]
  norm_num

/-- A single coordinate with cutoff one, the smallest nonzero probability:
it selects its upper endpoint on a sixteenth of the words, while the other
seven, at probability one, always do. -/
example : (Finset.univ.filter fun x : HashWords 1 => ∀ m, (octDraw x m).val * 1048576 <
    (![1, 16777216, 16777216, 16777216, 16777216, 16777216, 16777216, 16777216] :
      Fin 8 → ℕ) m).card = 2 ^ 28 := by
  rw [octDraw_high_count _ fun m => by fin_cases m <;> simp]
  simp only [Fin.prod_univ_eight]
  norm_num

/-- Cutoff 1,048,577 is one 24-bit word past the first nibble step, a
probability just above 1/16. Nibbles 0 and 1 both select the upper endpoint:
an eighth of the words, the bias `RoundingCoins.fixed_mean_error` bounds. -/
example : (Finset.univ.filter fun x : HashWords 1 =>
    (octDraw x 3).val * 1048576 < 1048577).card = 2 ^ 29 := by
  rw [octDraw_marginal 3 1048577 (by norm_num)]
  norm_num

end Transformer.CapriFourBit
