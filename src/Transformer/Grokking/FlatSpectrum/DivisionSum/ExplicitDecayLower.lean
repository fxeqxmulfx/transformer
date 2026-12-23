module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecay
public import Mathlib.Analysis.Real.Pi.Bounds

/-!
# An explicit weight decay from the least mass of a plan

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, by
`review/flat_spectrum.md`, Theorem G, item 1, and items WD2 and WD7.

Let the plan of `ExplicitDecay` carry at least `δ` on a connected set of questions. Then its
constants are bounded: the resistance is `2 · 97 / δ` (`isResistance_of_connected`), the spread is
at most `97 · 903264` (`planSpread_le`), and `|Ω| ≥ 9312`, since no question takes more than the
mass `97` of its pair (`card_le_ncard`). With `s = sin (π / 97)` the condition on the weight decay
becomes

    λ (√903264 / 9312 + √97 + 97² √903264 (1 + s) / (δ s²)) < 1

(`answers_of_plan_ge`), and since `s > 0.03237` it holds for `λ ≤ δ / 10¹⁰`
(`answers_of_decay_le_div`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

attribute [local instance] fact97

/-- A pattern that carries a plan has at least one cell for each row: `M N ≤ N |Ω|`. -/
lemma card_le_ncard {m n : Type*} [Fintype m] [Fintype n] [Nonempty n] {Ω : Set (m × n)}
    {plan : m → n → ℝ} (transport : IsTransportPlan Ω (fun _ => (Fintype.card n : ℝ))
      (fun _ => (Fintype.card m : ℝ)) plan) : (Fintype.card m : ℝ) ≤ Ω.ncard := by
  have bound := sum_le_card_nsmul (Set.toFinite Ω).toFinset (fun cell => plan cell.1 cell.2)
    (Fintype.card n) fun cell _ => plan_le_card transport cell.1 cell.2
  rw [sum_plan_eq transport, nsmul_eq_mul, ← Set.ncard_eq_toFinset_card Ω] at bound
  exact le_of_mul_le_mul_right bound (by exact_mod_cast Fintype.card_pos)

example := card_le_ncard (isTransportPlan_one (m := Fin 2) (n := Fin 1))

variable {k : Type*} [Fintype k] {Ω S : Set Question} {plan : Pair → ZMod 97 → ℝ}
  {decay lower : ℝ} {U : Matrix Pair k ℂ} {V : Matrix (ZMod 97) k ℂ}

/-- **An explicit weight decay from the least mass of a plan**: if a transport plan on the seen
questions `Ω` carries at least `δ > 0` on questions `S` that connect all pairs and summands, and
`λ (√903264 / 9312 + √97 + 97² √903264 (1 + sin (π/97)) / (δ sin² (π/97))) < 1`, every decayed
minimum answers every question. -/
theorem answers_of_plan_ge (transport : IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan)
    (lower_pos : 0 < lower) (connected : (patternGraph S).Connected)
    (bounded : ∀ cell ∈ S, lower ≤ plan cell.1 cell.2) (decay_pos : 0 < decay)
    (small : decay * (√903264 / 9312 + √97 + 97 ^ 2 * √903264 * (1 + Real.sin (Real.pi / 97)) /
      (lower * Real.sin (Real.pi / 97) ^ 2)) < 1)
    (minimal : IsDecayedMin (fitLoss Ω answerKernel) decay U V) (question : Question) :
    Answers (U * Vᴴ) question := by
  have norm_pos := sqrt_cells_pos
  have sine_pos := sin_pi_div_pos
  have resistant := isResistance_of_connected lower_pos transport.1 connected bounded
  have spread := planSpread_le (isTransportPlan_card_iff.mpr transport)
  have cells := card_le_ncard (isTransportPlan_card_iff.mpr transport)
  rw [card_pair, ZMod.card] at spread
  rw [card_pair] at cells
  rw [ZMod.card] at resistant
  norm_num at spread cells
  have square : √(903264 : ℝ) ^ 2 = 903264 := Real.sq_sqrt (by norm_num)
  refine answers_of_decay_mul_lt_one transport resistant decay_pos
    (lt_of_le_of_lt (mul_le_mul_of_nonneg_left ?_ decay_pos.le) small) minimal question
  refine add_le_add (add_le_add ?_ ?_) ?_
  · exact div_le_div_of_nonneg_left norm_pos.le (by norm_num) (by exact_mod_cast cells)
  · rw [div_le_iff₀ norm_pos, ← Real.sqrt_mul (by norm_num)]
    exact Real.sqrt_le_sqrt (spread.trans (by norm_num))
  · calc 2 * ((97 : ℕ) : ℝ) / lower * planSpread Ω plan * (1 + Real.sin (Real.pi / 97)) /
          (2 * √903264 * Real.sin (Real.pi / 97) ^ 2)
        ≤ 2 * ((97 : ℕ) : ℝ) / lower * (97 * √903264 ^ 2) * (1 + Real.sin (Real.pi / 97)) /
          (2 * √903264 * Real.sin (Real.pi / 97) ^ 2) := by
          rw [square]
          gcongr
          exact spread.trans (by norm_num)
      _ = 97 ^ 2 * √903264 * (1 + Real.sin (Real.pi / 97)) /
          (lower * Real.sin (Real.pi / 97) ^ 2) := by
          push_cast
          field_simp

/-- `0.03237 < sin (π / 97) < 0.0324`, from `x − x³ / 6 < sin x < x`. -/
lemma sin_pi_div_bounds :
    0.03237 < Real.sin (Real.pi / 97) ∧ Real.sin (Real.pi / 97) < 0.0324 := by
  have lower := Real.pi_gt_d4
  have upper := Real.pi_lt_d4
  have angle_pos : 0 < Real.pi / 97 := by positivity
  have angle_lower : 0.03238 < Real.pi / 97 := by
    rw [lt_div_iff₀ (by norm_num)]
    linarith
  have angle_upper : Real.pi / 97 < 0.0324 := by
    rw [div_lt_iff₀ (by norm_num)]
    linarith
  refine ⟨?_, (Real.sin_lt angle_pos).trans angle_upper⟩
  have cube : (Real.pi / 97) ^ 3 ≤ 0.0324 ^ 3 := pow_le_pow_left₀ angle_pos.le angle_upper.le 3
  have := Real.sin_gt_sub_cube angle_pos
  norm_num at cube
  linarith

/-- For `0 < δ ≤ 97` the weight decays `λ ≤ δ / 10¹⁰` satisfy the condition of
`answers_of_plan_ge`: its last summand is less than `9 · 10⁹ / δ`, the first two are less than
`11`. -/
lemma decay_mul_lt_one_of_le_div (lower_pos : 0 < lower) (lower_le : lower ≤ 97)
    (decay_pos : 0 < decay) (small : decay ≤ lower / 10 ^ 10) :
    decay * (√903264 / 9312 + √97 + 97 ^ 2 * √903264 * (1 + Real.sin (Real.pi / 97)) /
      (lower * Real.sin (Real.pi / 97) ^ 2)) < 1 := by
  obtain ⟨sine_lower, sine_upper⟩ := sin_pi_div_bounds
  have sine_pos := sin_pi_div_pos
  have norm_pos := sqrt_cells_pos
  have norm_lt : √(903264 : ℝ) < 951 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have root_lt : √(97 : ℝ) < 10 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  set sine := Real.sin (Real.pi / 97)
  have square : 0.03237 ^ 2 < sine ^ 2 := pow_lt_pow_left₀ sine_lower (by norm_num) two_ne_zero
  have last : 97 ^ 2 * √903264 * (1 + sine) / (lower * sine ^ 2) ≤ 9 * 10 ^ 9 / lower := by
    rw [div_le_div_iff₀ (by positivity) lower_pos]
    have numerator : 97 ^ 2 * √903264 * (1 + sine) ≤ 97 ^ 2 * 951 * 1.0324 := by
      gcongr
      linarith
    have denominator : 97 ^ 2 * 951 * 1.0324 ≤ 9 * 10 ^ 9 * sine ^ 2 := by
      norm_num at square ⊢
      linarith
    calc 97 ^ 2 * √903264 * (1 + sine) * lower ≤ 9 * 10 ^ 9 * sine ^ 2 * lower :=
          mul_le_mul_of_nonneg_right (numerator.trans denominator) lower_pos.le
      _ = 9 * 10 ^ 9 * (lower * sine ^ 2) := by ring
  have first : √903264 / 9312 + √97 ≤ 11 * 97 / lower := by
    rw [le_div_iff₀ lower_pos]
    have : √(903264 : ℝ) / 9312 ≤ 1 := by
      rw [div_le_one (by norm_num)]
      linarith
    exact mul_le_mul (by linarith) lower_le lower_pos.le (by norm_num)
  calc decay * (√903264 / 9312 + √97 + 97 ^ 2 * √903264 * (1 + sine) / (lower * sine ^ 2))
      ≤ lower / 10 ^ 10 * (11 * 97 / lower + 9 * 10 ^ 9 / lower) :=
        mul_le_mul small (add_le_add first last) (by positivity) (by positivity)
    _ < 1 := by
        field_simp
        norm_num

example := decay_mul_lt_one_of_le_div (lower := 1) (decay := 1 / 10 ^ 10) one_pos (by norm_num)
  (by norm_num) le_rfl

/-- The full table with the plan `1`, so `δ = 1`, at the weight decay `10⁻¹⁰`. -/
example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, minimal⟩ :=
    exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := 1 / 10 ^ 10) (by norm_num)
  exact ⟨U, V, answers_of_plan_ge (isTransportPlan_card_iff.mp isTransportPlan_one) one_pos
    (S := Set.univ) (connected_of_rigid (G := ℤ) fun _ _ vanishing pair summand =>
      vanishing (pair, summand) trivial) (fun _ _ => le_rfl) (by norm_num)
    (decay_mul_lt_one_of_le_div one_pos (by norm_num) (by norm_num) le_rfl) minimal⟩

/-- **The weight decay `δ / 10¹⁰` is small enough** for a plan with at least `δ` on a connected set
of questions: every decayed minimum answers every question. -/
theorem answers_of_decay_le_div
    (transport : IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan)
    (lower_pos : 0 < lower) (connected : (patternGraph S).Connected)
    (bounded : ∀ cell ∈ S, lower ≤ plan cell.1 cell.2) (decay_pos : 0 < decay)
    (small : decay ≤ lower / 10 ^ 10)
    (minimal : IsDecayedMin (fitLoss Ω answerKernel) decay U V) (question : Question) :
    Answers (U * Vᴴ) question := by
  -- A connected set of questions has a question, and that takes at most `97`.
  obtain ⟨cell, inside⟩ : S.Nonempty := by
    rw [← Set.ne_empty_iff_nonempty]
    rintro rfl
    have := rigid_of_preconnected (G := ℤ) connected.preconnected (fun _ => 1) (fun _ => 0)
      (fun cell inside => inside.elim) (0, 1) 0
    norm_num at this
  have most := plan_le_card (isTransportPlan_card_iff.mpr transport) cell.1 cell.2
  rw [ZMod.card] at most
  exact answers_of_plan_ge transport lower_pos connected bounded decay_pos
    (decay_mul_lt_one_of_le_div lower_pos ((bounded cell inside).trans (by exact_mod_cast most))
      decay_pos small) minimal question

/-- The same table and weight decay. -/
example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, minimal⟩ :=
    exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := 1 / 10 ^ 10) (by norm_num)
  exact ⟨U, V, answers_of_decay_le_div (isTransportPlan_card_iff.mp isTransportPlan_one) one_pos
    (S := Set.univ) (connected_of_rigid (G := ℤ) fun _ _ vanishing pair summand =>
      vanishing (pair, summand) trivial) (fun _ _ => le_rfl) (by norm_num) le_rfl minimal⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
