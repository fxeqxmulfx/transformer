module

public import Transformer.Grokking.Protocol.AdamLimit

/-!
# A run of AdamW started at a resting point stays there

Source: `review/flat_spectrum.md`, item WD20 (added). `AdamLimit` (WD13) shows that a limit `θ`
of AdamW satisfies `λ θ = −g(θ)/(|g(θ)| + ε)` in every coordinate. Conversely, a run started at
such a point never moves: its moments are `(1 − β₁ᵗ) g(θ)` and `(1 − β₂ᵗ) g(θ)²`, so the
corrected moments are `g(θ)` and `g(θ)²` from the first update on, and every update is
`−r (λ θ + g/(|g| + ε)) = 0` (`adamRun_eq_of_decay_mul_eq`). So the identity of WD13 describes
exactly the points where a run of AdamW can rest (`tendsto_adamRun_of_decay_mul_eq`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol

open Filter Topology

variable {ι : Type*} {h : Hyper} {g : (ι → ℝ) → ι → ℝ} {θ : ι → ℝ}

/-- **A run started where the identity of WD13 holds stays there** (`review/flat_spectrum.md`,
item WD20), with the moments `(1 − β₁ᵗ) g` and `(1 − β₂ᵗ) g²`. -/
theorem adamRun_eq_of_decay_mul_eq (hh : h.Regular)
    (hθ : ∀ i, h.decay * θ i = -(g θ i / (|g θ i| + h.eps))) (t : ℕ) :
    adamRun h (fun _ => g) θ t =
      ⟨θ, fun i => (1 - h.beta1 ^ t) * g θ i, fun i => (1 - h.beta2 ^ t) * g θ i ^ 2⟩ := by
  obtain ⟨-, h1, h1', h2, h2', he⟩ := hh
  induction t with
  | zero =>
    show (⟨θ, 0, 0⟩ : AdamState ι) = _
    congr 1 <;> funext i <;> simp
  | succ t ih =>
    rw [adamRun, ih]
    have hb1 := (one_sub_pow_pos h1 h1' (Nat.le_add_left 1 t)).ne'
    have hb2 := one_sub_pow_pos h2 h2' (Nat.le_add_left 1 t)
    simp only [adamStep]
    congr 1 <;> funext i
    · have hD : 0 < |g θ i| + h.eps := by positivity
      rw [show h.beta1 * ((1 - h.beta1 ^ t) * g θ i) + (1 - h.beta1) * g θ i =
          (1 - h.beta1 ^ (t + 1)) * g θ i by ring,
        show h.beta2 * ((1 - h.beta2 ^ t) * g θ i ^ 2) + (1 - h.beta2) * g θ i ^ 2 =
          (1 - h.beta2 ^ (t + 1)) * g θ i ^ 2 by ring,
        Real.sqrt_mul hb2.le, Real.sqrt_sq_eq_abs,
        mul_div_cancel_left₀ _ (Real.sqrt_pos.2 hb2).ne']
      have key : h.rateAt (t + 1) / (1 - h.beta1 ^ (t + 1)) *
          ((1 - h.beta1 ^ (t + 1)) * g θ i / (|g θ i| + h.eps)) =
          h.rateAt (t + 1) * (g θ i / (|g θ i| + h.eps)) := by
        field_simp
      rw [key]
      linear_combination (-h.rateAt (t + 1)) * hθ i
    · ring
    · ring

/-- **The parameters of such a run converge to its start.** -/
theorem tendsto_adamRun_of_decay_mul_eq (hh : h.Regular)
    (hθ : ∀ i, h.decay * θ i = -(g θ i / (|g θ i| + h.eps))) :
    Tendsto (fun t => (adamRun h (fun _ => g) θ t).params) atTop (𝓝 θ) :=
  tendsto_const_nhds.congr fun t => by rw [adamRun_eq_of_decay_mul_eq hh hθ t]

/-- At the weight decay `1` and `ε = 1/2`, the field `θ ↦ θ − 1` rests at `θ = 1/2`: there
`g = −1/2` and `−g/(|g| + ε) = (1/2)/1 = 1/2`. -/
example : Tendsto (fun t => (adamRun ⟨1, 0, 0, 0, 1 / 2, 1⟩
    (fun _ => fun θ (_ : Unit) => θ () - 1) (fun _ => 1 / 2) t).params) atTop
    (𝓝 fun _ => 1 / 2) :=
  tendsto_adamRun_of_decay_mul_eq (by norm_num [Hyper.Regular]) fun _ => by
    norm_num [abs_of_neg]

end Transformer.Grokking.Protocol
