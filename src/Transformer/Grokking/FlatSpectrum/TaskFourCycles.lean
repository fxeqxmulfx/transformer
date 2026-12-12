module

public import Transformer.Grokking.FlatSpectrum.ReadoutFree

/-!
# The fiber transport of a task and its four-cycles

Source: `review/flat_spectrum.md`, XS5 (added). For a task `f : 𝔽_p × 𝔽_p → 𝔽_p`, a readout `ρ`
and functions `g`, `h`, the trilinear sum is `∑_{a, b} ρ(f(a, b)) g(a) h(b) = ∑_c ρ(c) G(c)` with
`G(c) = ∑_{f(a, b) = c} g(a) h(b)`. Expanding the square,
`‖G‖² = ∑_{a, a'} g(a) conj g(a') M(a, a')` with `M(a, a') = ∑_{f(a, b) = f(a', b')} h(b) conj h(b')`,
so `‖G‖² ≤ ‖g‖² (∑ |M|²)^{1/2}`, and with `Φ(b, d) = h(b) conj h(d)`

  `∑_{a, a'} |M(a, a')|² = ∑_{x, y} Φ(x) conj Φ(y) N(x, y)`,

`N(x, y)` the number of four-cycles `f(a, b) = f(a', b')`, `f(a, d) = f(a', d')` for
`x = (b, d)` and `y = (b', d')`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

/-- The fiber transport of a task: `G(c) = ∑_{f(a, b) = c} g(a) h(b)`. -/
noncomputable def taskFiber (f : ZMod p → ZMod p → ZMod p) (g h : ZMod p → ℂ) (c : ZMod p) : ℂ :=
  ∑ a, ∑ b, if f a b = c then g a * h b else 0

/-- The row correlation `M(a, a') = ∑_{f(a, b) = f(a', b')} h(b) conj h(b')`. -/
noncomputable def taskCorr (f : ZMod p → ZMod p → ZMod p) (h : ZMod p → ℂ) (a a' : ZMod p) : ℂ :=
  ∑ b, ∑ b', if f a b = f a' b' then h b * star (h b') else 0

/-- The four-cycles of a task: `#{(a, a') | f(a, b) = f(a', b'), f(a, d) = f(a', d')}`. -/
def taskCycles (f : ZMod p → ZMod p → ZMod p) (b d b' d' : ZMod p) : ℕ :=
  #{x : ZMod p × ZMod p | f x.1 b = f x.2 b' ∧ f x.1 d = f x.2 d'}

/-- The trilinear sum is `∑_c ρ(c) G(c)`. -/
lemma sum_task_eq_sum_taskFiber (f : ZMod p → ZMod p → ZMod p) (ρ g h : ZMod p → ℂ) :
    ∑ a, ∑ b, ρ (f a b) * g a * h b = ∑ c, ρ c * taskFiber f g h c := by
  symm
  simp only [taskFiber, mul_sum, mul_ite, mul_zero]
  rw [sum_comm]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_ite_eq]
  simp only [mem_univ, ite_true]
  ring

example := sum_task_eq_sum_taskFiber (p := 2) (fun a b => a + b) (fun _ => 1) (fun _ => 1)
  fun _ => 1

/-- The conjugate of `if P then x else 0`. -/
lemma star_ite_zero (P : Prop) [Decidable P] (x : ℂ) :
    star (if P then x else 0) = if P then star x else 0 := by
  split_ifs <;> simp

example := star_ite_zero True (1 : ℂ)

/-- `‖G‖² = ∑_{a, a'} g(a) conj g(a') M(a, a')`. -/
lemma sum_norm_sq_taskFiber_eq (f : ZMod p → ZMod p → ZMod p) (g h : ZMod p → ℂ) :
    ((∑ c, ‖taskFiber f g h c‖ ^ 2 : ℝ) : ℂ) =
      ∑ a, ∑ a', g a * star (g a') * taskCorr f h a a' := by
  have hG : ((∑ c, ‖taskFiber f g h c‖ ^ 2 : ℝ) : ℂ) =
      ∑ c, star (taskFiber f g h c) * taskFiber f g h c := by
    push_cast
    exact sum_congr rfl fun c _ => by rw [Complex.star_def, mul_comm, Complex.mul_conj']
  rw [hG, ← sum_task_eq_sum_taskFiber f (fun c => star (taskFiber f g h c)) g h]
  simp only [taskFiber, taskCorr, star_sum, star_ite_zero, star_mul', sum_mul, mul_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun a' _ => ?_
  refine sum_congr rfl fun b _ => sum_congr rfl fun b' _ => ?_
  by_cases hab : f a b = f a' b'
  · rw [ite_eq_left hab.symm, ite_eq_left hab]
    ring
  · rw [ite_eq_right (Ne.symm hab), ite_eq_right hab]
    ring

example := sum_norm_sq_taskFiber_eq (p := 2) (fun a b => a + b) (fun _ => 1) fun _ => 1

/-- `‖G‖² ≤ ‖g‖² (∑_{a, a'} |M(a, a')|²)^{1/2}`. -/
lemma sum_norm_sq_taskFiber_le (f : ZMod p → ZMod p → ZMod p) (g h : ZMod p → ℂ) :
    ∑ c, ‖taskFiber f g h c‖ ^ 2 ≤
      (∑ a, ‖g a‖ ^ 2) * √(∑ a, ∑ a', ‖taskCorr f h a a'‖ ^ 2) := by
  have hnn : 0 ≤ ∑ c, ‖taskFiber f g h c‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hg : √(∑ a, ∑ a', ‖g a * star (g a')‖ ^ 2) = ∑ a, ‖g a‖ ^ 2 := by
    have : ∑ a, ∑ a', ‖g a * star (g a')‖ ^ 2 = (∑ a, ‖g a‖ ^ 2) ^ 2 := by
      rw [sq (∑ a, _), sum_mul_sum]
      refine sum_congr rfl fun a _ => sum_congr rfl fun a' _ => ?_
      rw [norm_mul, norm_star]
      ring
    rw [this, Real.sqrt_sq (sum_nonneg fun _ _ => sq_nonneg _)]
  calc ∑ c, ‖taskFiber f g h c‖ ^ 2 = ‖((∑ c, ‖taskFiber f g h c‖ ^ 2 : ℝ) : ℂ)‖ :=
        (Complex.norm_of_nonneg hnn).symm
    _ = ‖∑ a, ∑ a', g a * star (g a') * taskCorr f h a a'‖ := by
        rw [sum_norm_sq_taskFiber_eq]
    _ ≤ √(∑ a, ∑ a', ‖g a * star (g a')‖ ^ 2) * √(∑ a, ∑ a', ‖taskCorr f h a a'‖ ^ 2) :=
        norm_sum_sum_mul_le univ univ _ _
    _ = _ := by rw [hg]

example := sum_norm_sq_taskFiber_le (p := 2) (fun a b => a + b) (fun _ => 1) fun _ => 1

/-- `|M(a, a')|²` as a sum over pairs `x = (b, d)`, `y = (b', d')`. -/
lemma taskCorr_mul_star (f : ZMod p → ZMod p → ZMod p) (h : ZMod p → ℂ) (a a' : ZMod p) :
    taskCorr f h a a' * star (taskCorr f h a a') =
      ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p,
        if f a x.1 = f a' y.1 ∧ f a x.2 = f a' y.2 then
          h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) else 0 := by
  simp only [taskCorr, star_sum, star_ite_zero, star_mul', star_star, sum_mul_sum,
    Fintype.sum_prod_type]
  refine sum_congr rfl fun b _ => sum_congr rfl fun d _ => sum_congr rfl fun b' _ =>
    sum_congr rfl fun d' _ => ?_
  by_cases h1 : f a b = f a' b' <;> by_cases h2 : f a d = f a' d' <;> simp [h1, h2]
  ring

example := taskCorr_mul_star (p := 2) (fun a b => a + b) (fun _ => 1) 0 1

/-- Four nested sums, the outer two moved inside. -/
lemma sum_four_comm {α β : Type*} [Fintype α] [Fintype β] (F : α → α → β → β → ℂ) :
    ∑ a, ∑ a', ∑ x, ∑ y, F a a' x y = ∑ x, ∑ y, ∑ a, ∑ a', F a a' x y :=
  calc ∑ a, ∑ a', ∑ x, ∑ y, F a a' x y = ∑ a, ∑ x, ∑ a', ∑ y, F a a' x y :=
        sum_congr rfl fun _ _ => sum_comm
    _ = ∑ a, ∑ x, ∑ y, ∑ a', F a a' x y :=
        sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_comm
    _ = ∑ x, ∑ a, ∑ y, ∑ a', F a a' x y := sum_comm
    _ = ∑ x, ∑ y, ∑ a, ∑ a', F a a' x y := sum_congr rfl fun _ _ => sum_comm

example := sum_four_comm (α := Fin 2) (β := Fin 3) fun _ _ _ _ => 1

/-- **The four-cycle expansion**: `∑_{a, a'} |M(a, a')|² = ∑_{x, y} Φ(x) conj Φ(y) N(x, y)` with
`Φ(b, d) = h(b) conj h(d)`. -/
theorem sum_sum_norm_sq_taskCorr_eq (f : ZMod p → ZMod p → ZMod p) (h : ZMod p → ℂ) :
    ((∑ a, ∑ a', ‖taskCorr f h a a'‖ ^ 2 : ℝ) : ℂ) =
      ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p,
        h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) *
          (taskCycles f x.1 x.2 y.1 y.2 : ℂ) := by
  have hsq : ((∑ a, ∑ a', ‖taskCorr f h a a'‖ ^ 2 : ℝ) : ℂ) =
      ∑ a, ∑ a', taskCorr f h a a' * star (taskCorr f h a a') := by
    push_cast
    exact sum_congr rfl fun a _ => sum_congr rfl fun a' _ => by
      rw [Complex.star_def, Complex.mul_conj']
  rw [hsq]
  simp only [taskCorr_mul_star]
  calc ∑ a, ∑ a', ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p,
        (if f a x.1 = f a' y.1 ∧ f a x.2 = f a' y.2 then
          h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) else 0)
      = ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p, ∑ a, ∑ a',
        (if f a x.1 = f a' y.1 ∧ f a x.2 = f a' y.2 then
          h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) else 0) := by
        exact sum_four_comm _
    _ = _ := by
        refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
        rw [taskCycles, card_filter, Nat.cast_sum, Fintype.sum_prod_type, mul_sum]
        refine sum_congr rfl fun a _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun a' _ => ?_
        by_cases hc : f a x.1 = f a' y.1 ∧ f a x.2 = f a' y.2 <;> simp [hc]

example := sum_sum_norm_sq_taskCorr_eq (p := 2) (fun a b => a + b) fun _ => 1

end Transformer.Grokking.FlatSpectrum
