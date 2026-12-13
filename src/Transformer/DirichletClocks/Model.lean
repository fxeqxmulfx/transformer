module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Mathlib.Data.Matrix.Mul
public import Transformer.DirichletClocks.Certificate
public import Transformer.Landscape.Neural.Basic

/-!
# Meet Capri-Micro

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *Meet Capri-Micro* and
§ *How can a sum make a product?* (`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`).
The network as the note describes it, on `n` pairs of channels (width `2n`, `n = 64` in the note),
with RMSNorm `r = E / rms(E)` ("A tiny 10⁻⁵ is added under that root … we will ignore it"):

* `x₀ = r_a + J r_b`, `J (s, t) = (−t, s)` on each pair (`start`, `quarterTurn`);
* `x = x₀ + g · RMSNorm(Down · SiLU(Up · x₀))`, `g = 1/√2` (`state`); `z_q = ⟨x, r_q⟩` (`score`).

* `hidden_eq_add`: "Its input is Up_k · x₀ = Up_k · r_a + Up_k · J r_b: a number that depends on a,
  plus a number that depends on b."
* `card_paramIndex`: "97 embeddings and two 128 × 128 matrices, 45,184 numbers in total."
* `softmax_example`: "For scores 3, 1 and 0 over three candidates, the first gets probability
  e³ / (e³ + e¹ + e⁰) ≈ 0.84, and if it is the right one, the loss is about 0.17."
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Real
open Transformer.Landscape.Neural (silu)

/-- The channels: `n` pairs of numbers. -/
abbrev Chan (n : ℕ) := Fin n × Fin 2

/-- The index of the model's numbers: 97 embeddings, then the matrices `Up` and `Down`. -/
abbrev ParamIndex (n : ℕ) := (Fin 97 × Chan n) ⊕ (Chan n × Chan n) ⊕ (Chan n × Chan n)

/-- **Capri-Micro has 45,184 numbers** at width 128. -/
theorem card_paramIndex : Fintype.card (ParamIndex 64) = 45184 := by
  simp only [ParamIndex, Chan, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]

variable {n : ℕ}

/-- The embedding `E_r` of the remainder `r`. -/
def embed (θ : ParamIndex n → ℝ) (r : Fin 97) : Chan n → ℝ := fun i => θ (.inl (r, i))

/-- The matrix `Up`. -/
def up (θ : ParamIndex n → ℝ) : Matrix (Chan n) (Chan n) ℝ := fun i j => θ (.inr (.inl (i, j)))

/-- The matrix `Down`. -/
def down (θ : ParamIndex n → ℝ) : Matrix (Chan n) (Chan n) ℝ := fun i j => θ (.inr (.inr (i, j)))

/-- RMSNorm without its `10⁻⁵`: `v / rms(v)`. -/
noncomputable def rmsNorm (v : Chan n → ℝ) : Chan n → ℝ :=
  fun i => v i / √((∑ j, v j ^ 2) / Fintype.card (Chan n))

/-- `J`: a quarter turn of every pair, `(s, t) ↦ (−t, s)`. -/
def quarterTurn (v : Chan n → ℝ) : Chan n → ℝ :=
  fun i => if i.2 = 0 then -v (i.1, 1) else v (i.1, 0)

/-- The question `(a, b)` as one point, `x₀ = r_a + J r_b`. -/
noncomputable def start (θ : ParamIndex n → ℝ) (a b : Fin 97) : Chan n → ℝ :=
  rmsNorm (embed θ a) + quarterTurn (rmsNorm (embed θ b))

/-- The units `h = Up · x₀`. -/
noncomputable def hidden (θ : ParamIndex n → ℝ) (a b : Fin 97) : Chan n → ℝ :=
  (up θ).mulVec (start θ a b)

/-- The block: `x = x₀ + g · RMSNorm(Down · SiLU(Up · x₀))` with `g = 1/√2`. -/
noncomputable def state (θ : ParamIndex n → ℝ) (a b : Fin 97) : Chan n → ℝ :=
  start θ a b + (1 / √2 : ℝ) • rmsNorm ((down θ).mulVec (fun k => silu (hidden θ a b k)))

/-- The score of candidate `q`: `z_q = ⟨x, r_q⟩`. -/
noncomputable def score (θ : ParamIndex n → ℝ) (a b q : Fin 97) : ℝ :=
  ∑ i, state θ a b i * rmsNorm (embed θ q) i

/-- **A unit only adds**: its input is a number that depends on `a` plus one that depends on `b`. -/
theorem hidden_eq_add (θ : ParamIndex n → ℝ) (a b : Fin 97) (k : Chan n) :
    hidden θ a b k = (up θ).mulVec (rmsNorm (embed θ a)) k +
      (up θ).mulVec (quarterTurn (rmsNorm (embed θ b))) k := by
  rw [hidden, start, Matrix.mulVec_add, Pi.add_apply]

/-- **The note's softmax example**: for scores `3, 1, 0` the first candidate gets probability
between `0.84` and `0.85`, and its cross-entropy loss lies between `0.165` and `0.175`. -/
theorem softmax_example :
    0.84 < exp 3 / (exp 3 + exp 1 + exp 0) ∧ exp 3 / (exp 3 + exp 1 + exp 0) < 0.85 ∧
      0.165 < crossEntropy ![(3 : ℝ), 1, 0] 0 ∧ crossEntropy ![(3 : ℝ), 1, 0] 0 < 0.175 := by
  have e1 := exp_one_gt_d9
  have e2 := exp_one_lt_d9
  have h3 : exp 3 = exp 1 ^ 3 := by rw [← exp_natCast_mul]; norm_num
  have hl3 : (2.718 : ℝ) ^ 3 < exp 1 ^ 3 := by gcongr; linarith
  have hu3 : exp 1 ^ 3 < (2.7183 : ℝ) ^ 3 := by gcongr; linarith
  have hce : crossEntropy ![(3 : ℝ), 1, 0] 0 = log (exp 3 + exp 1 + exp 0) - 3 := by
    simp [crossEntropy, Fin.sum_univ_three]
  have hlo : exp 0.165 < 1.1797 := by
    have hb := Real.exp_bound (x := 0.165) (by norm_num [abs_of_pos]) (n := 3) (by norm_num)
    norm_num [Finset.sum_range_succ, Nat.factorial, abs_of_pos] at hb
    linarith [(abs_le.mp hb).2]
  have hhi : 1.1903 < exp 0.175 := by
    have hq := quadratic_le_exp_of_nonneg (x := 0.175) (by norm_num)
    norm_num at hq
    linarith
  have hpos : 0 < exp 1 ^ 3 := by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [lt_div_iff₀ (by positivity), h3, exp_zero]
    nlinarith
  · rw [div_lt_iff₀ (by positivity), h3, exp_zero]
    nlinarith
  · rw [hce, lt_sub_iff_add_lt, lt_log_iff_exp_lt (by positivity), exp_add, h3, exp_zero]
    nlinarith [mul_lt_mul_of_pos_right hlo hpos]
  · rw [hce, sub_lt_iff_lt_add, log_lt_iff_lt_exp (by positivity), exp_add, h3, exp_zero]
    nlinarith [mul_lt_mul_of_pos_right hhi hpos]

end Transformer.DirichletClocks
