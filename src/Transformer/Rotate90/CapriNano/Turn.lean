module

public import Transformer.Rotate90.CapriNano.Angle
public import Transformer.Rotate90.CapriNano.Dense

/-!
# A rotation after a rotation
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- The rotation `v` followed by `u`. -/
def turnK (p : ℕ) (v u : List ℕ) (k : List ℕ → Bool) : Bool :=
  two u fun a b => force (Nat.sub (Nat.pow 2 (Nat.add p 11)) b) fun nb =>
  guard (Nat.beq (lenL v) 2) <|
  packK p 2 (List.cons (List.cons a (List.cons b [])) (List.cons (List.cons nb (List.cons a [])) [])) fun Xs s =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) v Xs s k

theorem RotNear.mono {p Ec Es Ec' Es' : ℕ} {v : List ℕ} {θ : ℝ} (h : RotNear p Ec Es v θ) (hc : Ec ≤ Ec') (hs : Es ≤ Es') :
    RotNear p Ec' Es' v θ := by
  have hu := ulp_pos p
  refine ⟨h.length, h.digits, h.cos.trans ?_, h.sin.trans ?_⟩
  · exact mul_le_mul_of_nonneg_right (by exact_mod_cast hc) hu.le
  · exact mul_le_mul_of_nonneg_right (by exact_mod_cast hs) hu.le

private theorem turn_bounds {C S α β γ σ a b ε δ u : ℝ} (hC : |C| ≤ 1) (hS : |S| ≤ 1) (ha : |a| ≤ 1) (hb : |b| ≤ 1)
    (hγ : |C - γ| ≤ ε) (hσ : |S - σ| ≤ ε) (hα : |a - α| ≤ δ) (hβ : |b - β| ≤ δ) (hε : ε ≤ 1) {o : ℝ}
    (ho : |γ * α - σ * β - o| ≤ u) : |C * a - S * b - o| ≤ 2 * ε + 4 * δ + u := by
  have h₁ : |γ| ≤ 2 := by
    have := abs_sub_abs_le_abs_sub γ C
    rw [abs_sub_comm γ C] at this
    linarith
  have h₂ : |σ| ≤ 2 := by
    have := abs_sub_abs_le_abs_sub σ S
    rw [abs_sub_comm σ S] at this
    linarith
  have e : C * a - S * b - o = (C - γ) * a + γ * (a - α) - ((S - σ) * b + σ * (b - β)) + (γ * α - σ * β - o) := by ring
  have m₁ : |(C - γ) * a| ≤ ε * 1 := by
    rw [abs_mul]
    exact mul_le_mul hγ ha (abs_nonneg _) ((abs_nonneg _).trans hγ)
  have m₂ : |γ * (a - α)| ≤ 2 * δ := by
    rw [abs_mul]
    exact mul_le_mul h₁ hα (abs_nonneg _) (by norm_num)
  have m₃ : |(S - σ) * b| ≤ ε * 1 := by
    rw [abs_mul]
    exact mul_le_mul hσ hb (abs_nonneg _) ((abs_nonneg _).trans hσ)
  have m₄ : |σ * (b - β)| ≤ 2 * δ := by
    rw [abs_mul]
    exact mul_le_mul h₂ hβ (abs_nonneg _) (by norm_num)
  rw [e]
  have t₁ := abs_add_le ((C - γ) * a + γ * (a - α) - ((S - σ) * b + σ * (b - β))) (γ * α - σ * β - o)
  have t₂ := abs_sub ((C - γ) * a + γ * (a - α)) ((S - σ) * b + σ * (b - β))
  have t₃ := abs_add_le ((C - γ) * a) (γ * (a - α))
  have t₄ := abs_add_le ((S - σ) * b) (σ * (b - β))
  linarith

private theorem dec_neg {p b : ℕ} (hlt : b < 2 ^ (p + 11)) : dec p (p + 10) (2 ^ (p + 11) - b) = -dec p (p + 10) b := by
  unfold dec
  rw [Nat.cast_sub hlt.le, Nat.cast_pow, Nat.cast_ofNat, pow_succ]
  ring

private theorem combR_two {p a b c d : ℕ} {v : List ℕ} (hv : v.length = 2) (i : ℕ) : combR p (p + 10) v [[a, b], [c, d]] i =
    dec p (p + 10) (at' v 0) * dec p (p + 10) (at' [a, b] i) + dec p (p + 10) (at' v 1) * dec p (p + 10) (at' [c, d] i) := by
  unfold combR
  rw [hv, sum_range_succ, sum_range_one]
  rfl

private theorem turnK_out {p a b : ℕ} {v : List ℕ} (hv : v.length = 2) (hvd : Digits (p + 10) v) (hb : b < 2 ^ (p + 11))
    {k : List ℕ → Bool} (h : turnK p v [a, b] k = true) : ∃ out, out.length = 2 ∧ Digits (p + 10) out ∧
      |dec p (p + 10) (at' v 0) * dec p (p + 10) a - dec p (p + 10) (at' v 1) * dec p (p + 10) b -
        dec p (p + 10) (at' out 0)| ≤ ulp p ∧
      |dec p (p + 10) (at' v 0) * dec p (p + 10) b - dec p (p + 10) (at' v 1) * -dec p (p + 10) a -
        dec p (p + 10) (at' out 1)| ≤ ulp p ∧ k out = true := by
  change force (Nat.sub (Nat.pow 2 (Nat.add p 11)) b) (fun nb => guard (Nat.beq (lenL v) 2) <|
    packK p 2 [[a, b], [nb, a]] fun Xs s => linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) v Xs s k) = true at h
  rw [force_eq] at h
  have hneg : dec p (p + 10) (Nat.sub (Nat.pow 2 (Nat.add p 11)) b) = -dec p (p + 10) b := dec_neg hb
  generalize Nat.sub (Nat.pow 2 (Nat.add p 11)) b = nb at h hneg
  obtain ⟨-, h⟩ := of_guard h
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec _ h
  obtain ⟨out, hl, hd, hout, hk⟩ := linK_spec (n := 2) hP.packs hv.symm hM.width hP.length
    (by rw [hv]; exact hP.sums) hvd hM.digits (by rw [hv]; exact slot_bound p (by norm_num)) h
  have e₀ := hout 0 (by norm_num)
  have e₁ := hout 1 (by norm_num)
  rw [combR_two hv] at e₀ e₁
  simp only [List.getD_cons_zero, List.getD_cons_succ] at e₀ e₁
  rw [hneg] at e₀
  have hulp : (1 : ℝ) / 2 ^ p = ulp p := rfl
  rw [hulp] at e₀ e₁
  refine ⟨out, hl, hd, ?_, ?_, hk⟩
  · rw [abs_le]
    constructor <;> linarith [e₀.1, e₀.2]
  · rw [abs_le]
    constructor <;> linarith [e₁.1, e₁.2]

theorem turnK_spec {p E D : ℕ} (hp : E * ulp p ≤ 1) {v u : List ℕ} {θ φ : ℝ} (hv : RotNear p E E v θ)
    (hu : RotNear p D D u φ) {k : List ℕ → Bool} (h : turnK p v u k = true) :
    ∃ v', RotNear p (2 * E + 4 * D + 1) (2 * E + 4 * D + 1) v' (θ + φ) ∧ k v' = true := by
  obtain ⟨a, b, hab, -⟩ := two_spec (v := u) h
  subst hab
  obtain ⟨out, hl, hd, e₀, e₁, hk⟩ := turnK_out hv.length hv.digits (hu.digits 1) h
  have hc := hu.cos
  have hs := hu.sin
  change |Real.cos φ - dec p (p + 10) a| ≤ _ at hc
  change |Real.sin φ - dec p (p + 10) b| ≤ _ at hs
  have hcast : ((2 * E + 4 * D + 1 : ℕ) : ℝ) * ulp p = 2 * (E * ulp p) + 4 * (D * ulp p) + ulp p := by
    push_cast
    ring
  refine ⟨out, ⟨hl, hd, ?_, ?_⟩, hk⟩
  · rw [Real.cos_add, hcast]
    exact turn_bounds (Real.abs_cos_le_one θ) (Real.abs_sin_le_one θ) (Real.abs_cos_le_one φ) (Real.abs_sin_le_one φ)
      hv.cos hv.sin hc hs hp e₀
  · rw [Real.sin_add, hcast, show Real.sin θ * Real.cos φ + Real.cos θ * Real.sin φ =
      Real.cos θ * Real.sin φ - Real.sin θ * (-Real.cos φ) by ring]
    exact turn_bounds (Real.abs_cos_le_one θ) (Real.abs_sin_le_one θ) (Real.abs_sin_le_one φ)
      (by rw [abs_neg]; exact Real.abs_cos_le_one φ) hv.cos hv.sin hs (by rw [neg_sub_neg, abs_sub_comm]; exact hc) hp e₁

end

end Transformer.Rotate90.CapriNano
