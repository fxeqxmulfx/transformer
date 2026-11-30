module

public import Transformer.Rotate90.CapriNano.BackSound
public import Transformer.Rotate90.CapriNano.Dense
public import Transformer.Rotate90.CapriNano.SiteSound

/-!
# A residual block on the grid, forward
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- One layer's matrix, packed by rows and by columns, with its error
radius and an operator bound with 32 fractional bits. -/
structure Layer where
  rows : List ℕ
  rowSums : List ℕ
  cols : List ℕ
  colSums : List ℕ
  radius : ℕ
  op : ℕ

/-- What a layer's packed data says about the real matrix. -/
structure LayerNear (p : ℕ) {ι : Type*} [Fintype ι] [Enum ι 32] (l : Layer) (w : ι → ι → ℝ) : Prop where
  holds : ∃ A C : List (List ℕ), MatNear p l.radius l.op A w ∧ Packed p 32 A l.rows l.rowSums ∧
    IsMat p 32 32 C ∧ Packed p 32 C l.cols l.colSums ∧ ∀ i j : ι, (matv p C j i : ℝ) = matv p A i j

/-- The residual gain as a grid number `gn` and a bound `gj` with 32 fractional bits. -/
structure GainNear (p gn gj : ℕ) (gain : ℝ) : Prop where
  nonneg : 0 ≤ gain
  grid : |gain - gn * ulp p| ≤ ulp p
  le : gain ≤ fx gj

/-- The output and the traces of one block. -/
def blockK (p gn gj : ℕ) (l : Layer) (ρ : ℕ) (x : List ℕ)
    (k : ℕ → ℕ → ℕ → List ℕ → ℕ → ℕ → ℕ → List ℕ → ℕ → List ℕ → Bool) : Bool :=
  normK p ρ x fun I j ρn N =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) N (Layer.rows l) (Layer.rowSums l) fun P =>
  force (denseRadius (Layer.radius l) (Layer.op l) ρn) fun ρp =>
  normK p ρp P fun I' j' ρy Y =>
  reluK (Nat.add p 10) ρy Y fun F =>
  force (Nat.pow 2 p) fun one => force (Nat.add (Nat.pow 2 (Nat.add p 10)) gn) fun g =>
  lin2K p (Nat.add p 10) one g N F fun x' =>
  force (Nat.add (Nat.add ρn (mulUp ρy gj)) 14) fun ρ' => k I j ρn N I' j' ρy Y ρ' x'

variable {ι : Type*} [Fintype ι] [Enum ι 32]

theorem dec_bias_add (p e g : ℕ) : dec p e (2 ^ e + g) = g * ulp p := by
  unfold dec ulp
  push_cast
  ring

/-- The residual sum. -/
private theorem residual_near {p gn gj ρn ρy : ℕ} {gain : ℝ} {N F : List ℕ} {n y : ι → ℝ} (hg : GainNear p gn gj gain)
    (hn : Near p ρn N n) (hf : Near p ρy F y) (hF : nrm (vec p F : ι → ℝ) ≤ 567 / 100) {k : List ℕ → Bool}
    (h : lin2K p (p + 10) (2 ^ p) (2 ^ (p + 10) + gn) N F k = true) :
    ∃ out, Near p (ρn + mulUp ρy gj + 14) out (fun i => n i + gain * y i) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := lin2K_spec h
  refine ⟨out, ⟨hlen.trans hn.length, hdig, ?_⟩, hk⟩
  have hu := ulp_pos p
  have t₁ : nrm (fun i => (n i + gain * y i) - (vec p N i + gn * ulp p * (vec p F : ι → ℝ) i)) ≤
      ρn * ulp p + (gain * (ρy * ulp p) + ulp p * (567 / 100)) := by
    have e : (fun i => (n i + gain * y i) - (vec p N i + gn * ulp p * (vec p F : ι → ℝ) i)) =
        fun i => (n i - vec p N i) + (gain * (y i - vec p F i) + (gain - gn * ulp p) * (vec p F : ι → ℝ) i) := by
      funext i
      ring
    rw [e]
    refine (nrm_add_le _ _).trans (add_le_add hn.near ((nrm_add_le _ _).trans (add_le_add ?_ ?_)))
    · rw [nrm_mul, abs_of_nonneg hg.nonneg]
      exact mul_le_mul_of_nonneg_left hf.near hg.nonneg
    · rw [nrm_mul]
      exact mul_le_mul hg.grid hF (nrm_nonneg _) hu.le
  have t₂ : nrm (fun i => (vec p N i + gn * ulp p * (vec p F : ι → ℝ) i) - vec p out i) ≤ 6 * ulp p := by
    refine nrm_le_six hu.le fun i => ?_
    have := hout (idx i) (by rw [hn.length]; exact idx_lt i)
    rw [dec_bias_add] at this
    push_cast at this
    rw [div_self (by positivity), one_mul] at this
    exact abs_floor this
  have t := nrm_sub_le (fun i => n i + gain * y i) (fun i => vec p N i + gn * ulp p * (vec p F : ι → ℝ) i) (vec p out)
  have h₁ : gain * ρy ≤ mulUp ρy gj :=
    (mul_comm _ _).trans_le ((mul_le_mul_of_nonneg_left hg.le (Nat.cast_nonneg _)).trans (mul_fx_le_mulUp ρy gj))
  push_cast
  nlinarith

theorem blockK_spec {p gn gj ρ : ℕ} {gain : ℝ} {l : Layer} {w : ι → ι → ℝ} {X : List ℕ} {x : ι → ℝ}
    (hg : GainNear p gn gj gain) (hl : LayerNear p l w) (hx : Near p ρ X x)
    {k : ℕ → ℕ → ℕ → List ℕ → ℕ → ℕ → ℕ → List ℕ → ℕ → List ℕ → Bool} (h : blockK p gn gj l ρ X k = true) :
    ∃ I j ρn N I' j' ρy Y ρ' X', Site p I j ρn N x ∧ Site p I' j' ρy Y (dense w (rmsNorm epsilon x)) ∧
      (∀ i : ι, 0 < (vec p Y : ι → ℝ) i ↔ 0 < rmsNorm epsilon (dense w (rmsNorm epsilon x)) i) ∧
      Near p ρ' X' (Scale.block epsilon gain w x) ∧ k I j ρn N I' j' ρy Y ρ' X' = true := by
  have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
  obtain ⟨A, C, hA, hP, -⟩ := hl.holds
  simp only [blockK, force_eq] at h
  obtain ⟨I, j, ρn, N, hs, h⟩ := normK_spec hx h
  obtain ⟨P, hpre, h⟩ := dense_near hA hP hs.near ((nrm_rmsNorm_le epsilon_pos x).trans sqrt_card_le) h
  obtain ⟨I', j', ρy, Y, hs', h⟩ := normK_spec hpre h
  obtain ⟨F, hF, hsign, h⟩ := reluK_near hs'.near h
  have hFn : nrm (vec p F : ι → ℝ) ≤ 567 / 100 := by
    have h1 := nrm_le_add_sub (vec p F) fun i => max (rmsNorm epsilon (dense w (rmsNorm epsilon x)) i) 0
    rw [nrm_sub_comm] at h1
    have h2 : nrm (fun i => max (rmsNorm epsilon (dense w (rmsNorm epsilon x)) i) 0) ≤ 1449 / 256 :=
      (nrm_mono fun i => by
        rw [abs_of_nonneg (le_max_right _ _)]
        exact max_le (le_abs_self _) (abs_nonneg _)).trans ((nrm_rmsNorm_le epsilon_pos _).trans sqrt_card_le)
    linarith [hs'.small, hF.near]
  obtain ⟨X', hX', hk⟩ := residual_near hg hs.near hF hFn h
  have e : Scale.block epsilon gain w x = fun i =>
      rmsNorm epsilon x i + gain * max (rmsNorm epsilon (dense w (rmsNorm epsilon x)) i) 0 := by
    funext i
    rw [max_comm]
    rfl
  exact ⟨I, j, ρn, N, I', j', ρy, Y, _, X', hs, hs', hsign, e ▸ hX', hk⟩

end

end Transformer.Rotate90.CapriNano
