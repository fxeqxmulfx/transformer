module

public import Transformer.TwoBases.TablePrice.Along
public import Transformer.TwoBases.TablePrice.Mixed
public import Transformer.TwoBases.TablePrice.Turn

/-!
# Weights on the seen pairs that make the clock the cheapest of all layers

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Give every seen pair the weight
`1 + extra pair`, and every hidden pair the weight `0`, so that `extra` is `-1` there. Let `extra`
be balanced (`IsBalanced`) and small: a unit gets at most `√|G| / 5` times its sizes out of it.

* `norm_one_add_pairing_le`: then no unit gets more out of the weighed pairs than `√|G|` times its
  sizes, as if every pair were seen, and only single characters get as much.
* `isLeast_of_extra`: so the least price of any layer that leads by `1` at the seen pairs is
  `(|G| - 1) √|G|`, that of the clock.
* `isClock_of_extra`: and every layer of that price is a clock. It leads by `1` at the hidden pairs
  too, of which nothing was asked.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- A unit gets at most `√|G| / 5` times its sizes out of the extra weights. -/
def IsSmall (extra : G × G → ℝ) : Prop := ∀ left right out : G → ℂ,
  ‖weighedPairing extra left right out‖ ≤
    √(Fintype.card G : ℝ) * (1 / 5 * (size left * size right * size out))

/-- What a unit gets out of all pairs alike, with one character set apart: the character that its
third function has most of. -/
lemma exists_character_norm_le (left right out : G → ℂ) :
    ∃ (character : AddChar G ℂ) (second : ℝ), 0 ≤ second ∧
      second ≤ ‖transform out (-character)‖ / √(Fintype.card G : ℝ) ∧
      second ^ 2 ≤ size (across out (-character)) ^ 2 ∧
      ‖weighedPairing (fun _ => 1) left right out‖ ≤ √(Fintype.card G : ℝ) *
        (size (along left character) * size (along right character) *
          (‖transform out (-character)‖ / √(Fintype.card G : ℝ)) +
        second * (size (across left character) * size (across right character))) := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  obtain ⟨character, most⟩ := Finite.exists_max fun other : AddChar G ℂ =>
    ‖transform out (-other)‖
  obtain ⟨other, next⟩ := Finite.exists_max fun other : AddChar G ℂ =>
    ‖transform (across out (-character)) (-other)‖
  set second := ‖transform (across out (-character)) (-other)‖ with second_def
  have below : ∀ third, third ≠ character → ‖transform out (-third)‖ ≤ second :=
    fun third different => by
      have h := next third
      rwa [transform_across, ite_eq_right fun same => different (neg_injective same)] at h
  refine ⟨character, second / √(Fintype.card G : ℝ), by positivity, ?_, ?_, ?_⟩
  · refine div_le_div_of_nonneg_right ?_ root_pos.le
    rw [second_def, transform_across]
    split_ifs
    · simp
    · exact most other
  · rw [div_pow, Real.sq_sqrt card_pos.le, div_le_iff₀ card_pos, mul_comm, ← sum_norm_sq_transform]
    exact single_le_sum (f := fun third => ‖transform (across out (-character)) third‖ ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ (-other))
  · have h := card_mul_weighedPairing_one left right out
    rw [← add_sum_erase _ _ (mem_univ character)] at h
    have rest : ‖∑ third ∈ univ.erase character, transform left third * transform right third *
        transform out (-third)‖ ≤ second * (Fintype.card G *
          (size (across left character) * size (across right character))) := by
      calc _ ≤ ∑ third ∈ univ.erase character, second *
            (‖transform (across left character) third‖ *
              ‖transform (across right character) third‖) := by
            refine (norm_sum_le _ _).trans (sum_le_sum fun third member => ?_)
            have different := ne_of_mem_erase member
            rw [transform_across, transform_across, ite_eq_right different,
              ite_eq_right different, norm_mul, norm_mul, mul_comm second]
            exact mul_le_mul_of_nonneg_left (below third different) (by positivity)
        _ ≤ second * ∑ third, ‖transform (across left character) third‖ *
              ‖transform (across right character) third‖ := by
            rw [← mul_sum]
            exact mul_le_mul_of_nonneg_left (sum_le_univ_sum_of_nonneg fun _ => by positivity)
              (norm_nonneg _)
        _ ≤ _ := mul_le_mul_of_nonneg_left (sum_norm_mul_transform_le _ _) (norm_nonneg _)
    have total := (congrArg norm h).le.trans ((norm_add_le _ _).trans (add_le_add_right rest _))
    rw [norm_mul, norm_mul, norm_mul, Complex.norm_natCast] at total
    refine le_of_mul_le_mul_left (total.trans_eq ?_) card_pos
    rw [size_along, size_along]
    generalize √(Fintype.card G : ℝ) = length at root root_pos ⊢
    rw [← root]
    field_simp

/-- **A unit against the seen pairs gets no more than against all**: at most `√|G|` times its sizes,
if the extra weights are balanced and small. A unit that gets as much is a single character. -/
theorem norm_one_add_pairing_le {extra : G × G → ℝ} (balanced : IsBalanced extra)
    (small : IsSmall extra) (left right out : G → ℂ) :
    ‖weighedPairing (fun pair => 1 + extra pair) left right out‖ ≤
      √(Fintype.card G : ℝ) * (size left * size right * size out) ∧
    (√(Fintype.card G : ℝ) * (size left * size right * size out) ≤
        ‖weighedPairing (fun pair => 1 + extra pair) left right out‖ →
      size left * size right * size out ≠ 0 → ∃ (character : AddChar G ℂ) (scale : ℂ),
        ∀ x c q, left x * right c * out q = scale * character (q - x - c)) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have sum_pairing : weighedPairing (fun pair => 1 + extra pair) left right out =
      weighedPairing (fun _ => 1) left right out + weighedPairing extra left right out := by
    simp only [weighedPairing, ← sum_add_distrib]
    exact sum_congr rfl fun pair _ => by push_cast; ring
  by_cases zero : size left * size right * size out = 0
  · refine ⟨?_, fun _ nonzero => (nonzero zero).elim⟩
    have none : ∀ pair : G × G, left pair.1 * right pair.2 * out (pair.1 + pair.2) = 0 := by
      rcases mul_eq_zero.mp zero with h | h
      · rcases mul_eq_zero.mp h with h | h
        · have := not_not.mp (size_ne_zero.not.mp (not_not.mpr h))
          simp [this]
        · have := not_not.mp (size_ne_zero.not.mp (not_not.mpr h))
          simp [this]
      · have := not_not.mp (size_ne_zero.not.mp (not_not.mpr h))
        simp [this]
    simp [weighedPairing, none, zero]
  have left_pos := (zero_le_size left).lt_of_ne' (left_ne_zero_of_mul (left_ne_zero_of_mul zero))
  have right_pos := (zero_le_size right).lt_of_ne' (right_ne_zero_of_mul (left_ne_zero_of_mul zero))
  have out_pos := (zero_le_size out).lt_of_ne' (right_ne_zero_of_mul zero)
  obtain ⟨character, second, second_nonneg, second_le, second_sq_le, alike⟩ :=
    exists_character_norm_le left right out
  have squares : ∀ (function : G → ℂ) (other : AddChar G ℂ),
      size (along function other) ^ 2 + size (across function other) ^ 2 = size function ^ 2 :=
    fun function other => by
      rw [size_along, div_pow, Real.sq_sqrt card_pos.le, size_across_sq]
  have out_along : ‖transform out (-character)‖ / √(Fintype.card G : ℝ) =
      size (along out (-character)) := (size_along _ _).symm
  rw [out_along] at second_le alike
  have mixed := mixed_le (zero_le_size (along out (-character))) second_nonneg left_pos right_pos
    out_pos (squares left character) (squares right character) (squares out (-character)) second_le
    second_sq_le
  have total : ‖weighedPairing (fun pair => 1 + extra pair) left right out‖ ≤
      √(Fintype.card G : ℝ) * (size (along left character) * size (along right character) *
        size (along out (-character)) +
        second * (size (across left character) * size (across right character)) + 1 / 5 *
        (size (across left character) * size (across right character) * size out +
          size (along left character) * size (across right character) *
            size (across out (-character)) +
          size (across left character) * size (along right character) *
            size (across out (-character)))) := by
    rw [sum_pairing, weighedPairing_eq balanced character]
    refine (norm_add_le _ _).trans ((add_le_add alike (norm_add₃_le.trans (add_le_add
      (add_le_add (small _ _ _) (small _ _ _)) (small _ _ _)))).trans_eq ?_)
    ring
  refine ⟨total.trans (mul_le_mul_of_nonneg_left mixed.1 root_pos.le), fun attained _ => ?_⟩
  obtain ⟨left_none, right_none, out_none⟩ :=
    mixed.2 (le_of_mul_le_mul_left (attained.trans total) root_pos)
  refine ⟨character, transform left character / Fintype.card G * (transform right character /
    Fintype.card G) * (transform out (-character) / Fintype.card G), fun x c q => ?_⟩
  rw [eq_along_of_across left_none, eq_along_of_across right_none, eq_along_of_across out_none,
    AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_conj, sub_eq_add_neg, sub_eq_add_neg,
    AddChar.map_add_eq_mul, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj,
    AddChar.map_neg_eq_conj]
  ring

variable [DecidableEq G] {seen : Finset (G × G)} {extra : G × G → ℝ}

omit [DecidableEq G] in
/-- The weights of the pairs sum to their number. -/
lemma sum_one_add (balanced : IsBalanced extra) :
    ∑ pair, (1 + extra pair) = (Fintype.card G : ℝ) * Fintype.card G := by
  rw [sum_add_distrib, Fintype.sum_prod_type extra, sum_congr rfl fun x _ => balanced.2.1 x]
  simp

/-- **The clock is the cheapest of all layers** that lead by `1` at the seen pairs, if the pairs
have such weights. -/
theorem isLeast_of_extra (balanced : IsBalanced extra) (small : IsSmall extra)
    (nonneg : ∀ pair, 0 ≤ 1 + extra pair) (hidden : ∀ pair ∉ seen, 1 + extra pair = 0) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen})
      ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) := by
  refine ⟨⟨clockLayer univ, fun pair _ => leads_clockLayer univ pair (by simp),
    by simpa using price_clockLayer (univ : Finset G)⟩, ?_⟩
  rintro _ ⟨layer, leads, rfl⟩
  refine le_of_root_mul_le (Nat.cast_nonneg _) layer.price_nonneg ?_
  have h := leads.weight_le_price nonneg hidden fun j => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_one_add_pairing_le balanced small _ _ _).1
  rwa [sum_one_add balanced] at h

omit [DecidableEq G] in
/-- **Every layer of the least price is a clock**, and leads by `1` at the hidden pairs too. -/
theorem isClock_of_extra (balanced : IsBalanced extra) (small : IsSmall extra)
    (nonneg : ∀ pair, 0 ≤ 1 + extra pair) (hidden : ∀ pair ∉ seen, 1 + extra pair = 0)
    (nonempty : seen.Nonempty) {layer : Layer G} (leads : layer.Leads seen)
    (cheapest : layer.price = (Fintype.card G - 1) * √(Fintype.card G : ℝ)) :
    layer.IsClock ∧ layer.Leads univ := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have h := leads.weight_le_sum nonneg hidden
  have unit_le := fun j => Layer.re_centered_le (Real.sqrt_nonneg _)
    (norm_one_add_pairing_le balanced small (layer.left j) (layer.right j)
      (centered (layer.out j))).1
  have total : ∑ j, (weighedPairing (fun pair => 1 + extra pair) (layer.left j) (layer.right j)
      (centered (layer.out j))).re = ∑ j, √(Fintype.card G : ℝ) *
        (size (layer.left j) * size (layer.right j) * size (layer.out j)) := by
    refine le_antisymm (sum_le_sum fun j _ => unit_le j) (le_trans (le_of_eq ?_) h)
    rw [← mul_sum, ← Layer.price, cheapest, sum_one_add balanced]
    field_simp
    linear_combination (Fintype.card G - 1 : ℝ) * root
  have attained := fun j =>
    (sum_eq_sum_iff_of_le fun j _ => unit_le j).mp total j (mem_univ j)
  have units : ∀ j, ∃ (character : AddChar G ℂ) (scale : ℂ), ∀ x c q,
      layer.left j x * layer.right j c * layer.out j q = scale * character (q - x - c) :=
    fun j => by
      by_cases zero : size (layer.left j) * size (layer.right j) * size (layer.out j) = 0
      · refine ⟨0, 0, fun x c q => ?_⟩
        rw [zero_mul]
        rcases mul_eq_zero.mp zero with h | h
        · rcases mul_eq_zero.mp h with h | h
          · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
          · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
        · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
      have inputs_pos : 0 < size (layer.left j) * size (layer.right j) :=
        (mul_nonneg (zero_le_size _) (zero_le_size _)).lt_of_ne' (left_ne_zero_of_mul zero)
      have bound := norm_one_add_pairing_le balanced small (layer.left j) (layer.right j)
        (centered (layer.out j))
      have reached := (attained j).ge.trans (Complex.re_le_norm _)
      -- the mean of `out` is zero, for taking it out would make the unit smaller
      have full : size (centered (layer.out j)) = size (layer.out j) := by
        refine le_antisymm (size_centered_le _) (le_of_mul_le_mul_left ?_ inputs_pos)
        exact le_of_mul_le_mul_left (reached.trans bound.1) root_pos
      have mean : ∑ x, layer.out j x = 0 := by
        have h := size_centered_sq (layer.out j)
        rw [full, eq_sub_iff_add_eq, add_eq_left, div_eq_zero_iff] at h
        simpa using h.resolve_right card_pos.ne'
      have same : centered (layer.out j) = layer.out j := funext fun x => by
        rw [centered, mean, zero_div, sub_zero]
      rw [same] at bound reached
      exact bound.2 reached zero
  choose character scale value using units
  have clock : layer.IsClock := ⟨fun distance => ∑ j, scale j * character j distance,
    fun x c q => by simp only [Layer.scores, unitScores, value]⟩
  exact ⟨clock, clock.leads_univ nonempty leads⟩

end Transformer.TwoBases.TablePrice
