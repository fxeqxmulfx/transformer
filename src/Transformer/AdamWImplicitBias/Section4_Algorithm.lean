module

public import Transformer.AdamWImplicitBias.Section3_KKT
public import Transformer.AdamWImplicitBias.Section2_SteepestDescent

/-!
# Algorithm 1: Adam with `ℓ2` regularization and AdamW

Xie and Li, arXiv:2404.04454, Algorithm 1 (§1), on `ℝ^d = Fin d → ℝ`, whose Mathlib norm is the
`ℓ∞` norm of §4.

`AdamWRecursion` is the loop of Algorithm 1 for an arbitrary gradient sequence `g_t` and
arbitrary initial buffers: Lemma 4.3 allows any gradients ("even when the gradient is
stochastic", §4) and Appendix B.3 starts from nonzero buffers. `IsAdamW` is Algorithm 1 itself,
AdamW (green): `m_0 = v_0 = 0` and `g_t = ∇L(x_{t−1})`. `IsAdamL2` is Adam with `ℓ2`
regularization (purple): `g_t = ∇L(x_{t−1}) + λx_{t−1}` and no decoupled decay.

The update `Δ_t = m_t/√v_t` (`adamDirection`) is taken coordinatewise, without `ε` and without
bias correction, as in Algorithm 1. A coordinate with `v_{t,j} = 0` has had only zero gradients
when `β₂ < 1`, so `m_{t,j} = 0` and Lean's `0/0 = 0` makes its update `0`; the source leaves that
case implicit.
-/

@[expose] public section

noncomputable section

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

/-- The update `Δ = m/√v` of Algorithm 1, coordinatewise. -/
def adamDirection (m v : Fin d → ℝ) : Fin d → ℝ :=
  fun j => m j / √(v j)

/-- The coordinates `∂_j L(x)` of the gradient. -/
def coordGrad (L : (Fin d → ℝ) → ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  fun j => fderiv ℝ L x (Pi.single j 1)

/-- The loop of Algorithm 1 with decoupled weight decay, for a gradient sequence `g_t`:
`m_t = β₁m_{t−1} + (1 − β₁)g_t`, `v_t = β₂v_{t−1} + (1 − β₂)g_t²` and
`x_t = x_{t−1} − η_t m_t/√v_t − λη_t x_{t−1}` for `t ≥ 1`. -/
def AdamWRecursion (β₁ β₂ decay : ℝ) (η : ℕ → ℝ) (g x m v : ℕ → Fin d → ℝ) : Prop :=
  ∀ t, m (t + 1) = β₁ • m t + (1 - β₁) • g (t + 1) ∧
    v (t + 1) = β₂ • v t + (1 - β₂) • g (t + 1) ^ 2 ∧
    x (t + 1) = x t - η (t + 1) • adamDirection (m (t + 1)) (v (t + 1)) - (decay * η (t + 1)) • x t

/-- Algorithm 1, AdamW: `m_0 = v_0 = 0`, `g_t = ∇L(x_{t−1})`, decoupled weight decay `λ`. -/
def IsAdamW (L : (Fin d → ℝ) → ℝ) (β₁ β₂ decay : ℝ) (η : ℕ → ℝ) (x m v : ℕ → Fin d → ℝ) :
    Prop :=
  m 0 = 0 ∧ v 0 = 0 ∧ AdamWRecursion β₁ β₂ decay η (fun t => coordGrad L (x (t - 1))) x m v

/-- Algorithm 1, Adam with `ℓ2` regularization: `m_0 = v_0 = 0`,
`g_t = ∇L(x_{t−1}) + λx_{t−1}`, no decoupled weight decay. -/
def IsAdamL2 (L : (Fin d → ℝ) → ℝ) (β₁ β₂ decay : ℝ) (η : ℕ → ℝ) (x m v : ℕ → Fin d → ℝ) :
    Prop :=
  m 0 = 0 ∧ v 0 = 0 ∧
    AdamWRecursion β₁ β₂ 0 η (fun t => coordGrad L (x (t - 1)) + decay • x (t - 1)) x m v

@[simp]
theorem adamDirection_zero_left (v : Fin d → ℝ) : adamDirection 0 v = 0 := by
  ext j
  simp [adamDirection]

@[simp]
theorem coordGrad_const (c : ℝ) (x : Fin d → ℝ) : coordGrad (fun _ => c) x = 0 := by
  ext j
  simp [coordGrad]

/-- The run of AdamW that starts at `0` on a constant loss stays at `0`. -/
theorem isAdamW_const (c β₁ β₂ decay : ℝ) (η : ℕ → ℝ) :
    IsAdamW (d := d) (fun _ => c) β₁ β₂ decay η 0 0 0 :=
  ⟨rfl, rfl, fun t => by simp⟩

/-- The run of Adam with `ℓ2` regularization that starts at `0` on a constant loss stays at
`0`. -/
theorem isAdamL2_const (c β₁ β₂ decay : ℝ) (η : ℕ → ℝ) :
    IsAdamL2 (d := d) (fun _ => c) β₁ β₂ decay η 0 0 0 :=
  ⟨rfl, rfl, fun t => by simp⟩

end Transformer.AdamWImplicitBias
