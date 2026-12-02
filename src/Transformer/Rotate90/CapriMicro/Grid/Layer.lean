module

public import Transformer.Rotate90.CapriMicro.Grid.Rms
public import Transformer.Rotate90.CapriMini.Projected
public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# A capri-micro layer on the grid

Source: the capri-norm forward pass `Transformer.Rotate90.CapriMicro.CapriNorm.hidden_eq_fold`:
one layer adds `g · RMSNorm(Down · RMSNorm(ReLU(Up · x)))` to the residual stream `x`.

`stepK` runs the six grid steps of one layer on 16 digits: the up map, the ReLU, RMSNorm
over the 16 inner entries, the down map, RMSNorm over the channels and the residual write.
`passK` runs the layers in order. A `Stage` holds a layer's matrices packed for `linK` and
bounds of their Frobenius norms; `StageNear` says what these data are for the real matrices.
`gainK` finds the grid digit of the residual gain `1 / √8` of four layers.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Transformer.Rotate90.CapriMini (epsilon residualGain)
open Transformer.Rotate90.Scale (ProjectedLayer)
open Finset Landscape.Neural

noncomputable section

/-- The 16 inner coordinates of capri-micro in their order. -/
instance : Enum (CapriMini.Projected.Inner 16) 16 := ⟨Equiv.refl _⟩

/-- One capri-norm layer with gain `g`, as in `CapriNorm.hidden_eq_fold`. -/
def blockMap (g : ℝ) (x : CapriMini.Paired.Channel 8 → ℝ)
    (block : ProjectedLayer (CapriMini.Paired.Channel 8) (CapriMini.Projected.Inner 16)) :
    CapriMini.Paired.Channel 8 → ℝ := fun i =>
  x i + g * rmsNorm epsilon
    (dense block.down (rmsNorm epsilon (fun j => max 0 (dense block.up x j)))) i

/-- A layer's matrices packed by rows, with bounds of their Frobenius norms. -/
structure Stage where
  upRows : List ℕ
  upSums : List ℕ
  up : ℕ
  downRows : List ℕ
  downSums : List ℕ
  down : ℕ

/-- What a stage's data says about the real matrices: they are its grid matrices. -/
structure StageNear (p : ℕ) (s : Stage)
    (U : CapriMini.Paired.Channel 8 → CapriMini.Projected.Inner 16 → ℝ)
    (W : CapriMini.Projected.Inner 16 → CapriMini.Paired.Channel 8 → ℝ) : Prop where
  up : ∃ A, IsMat p 16 16 A ∧ Packed p 16 A s.upRows s.upSums ∧ frob U ≤ s.up ∧ U = matv p A
  down : ∃ A, IsMat p 16 16 A ∧ Packed p 16 A s.downRows s.downSums ∧ frob W ≤ s.down ∧
    W = matv p A

/-- One layer on the grid, with gain digit `d`. -/
def stepK (p d : ℕ) (s : Stage) (ρ : ℕ) (X : List ℕ) (k : ℕ → List ℕ → Bool) : Bool :=
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) X (Stage.upRows s) (Stage.upSums s) fun U =>
  rectK (Nat.add p 10) U fun H =>
  rmsK p (Nat.add (Nat.mul (Stage.up s) ρ) 4) H fun ρn N =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) N (Stage.downRows s) (Stage.downSums s) fun D =>
  rmsK p (Nat.add (Nat.mul (Stage.down s) ρn) 4) D fun ρm M =>
  writeK p d X M fun X' => k (Nat.add (Nat.add ρ ρm) 4100) X'

/-- A gain digit within one grid unit of a gain in `[0, 1]`. -/
structure GainNear (p d : ℕ) (g : ℝ) : Prop where
  nonneg : 0 ≤ g
  le_one : g ≤ 1
  near : |g - dec p (p + 10) d| ≤ ulp p

theorem stepK_near {p d ρ : ℕ} {s : Stage} {U W} {g : ℝ} (hs : StageNear p s U W)
    (hg : GainNear p d g) {X : List ℕ} {x : CapriMini.Paired.Channel 8 → ℝ} (hx : Near p ρ X x)
    {k : ℕ → List ℕ → Bool} (h : stepK p d s ρ X k = true) :
    ∃ ρ' X', Near p ρ' X' (blockMap g x ⟨U, W⟩) ∧ k ρ' X' = true := by
  obtain ⟨A, hA, hPA, hFA, rfl⟩ := hs.up
  obtain ⟨B, hB, hPB, hFB, rfl⟩ := hs.down
  obtain ⟨Uo, hU, h⟩ := dense_near (κ := CapriMini.Paired.Channel 8)
    (ι := CapriMini.Projected.Inner 16) hA hPA hFA hx h
  obtain ⟨Ho, hH, h⟩ := rectK_near hU h
  obtain ⟨No, hN, h⟩ := rmsK_near hH h
  obtain ⟨Do, hD, h⟩ := dense_near (κ := CapriMini.Projected.Inner 16)
    (ι := CapriMini.Paired.Channel 8) hB hPB hFB hN h
  obtain ⟨Mo, hM, h⟩ := rmsK_near hD h
  obtain ⟨X', hX', h⟩ := writeK_near hx hM hg.nonneg hg.le_one hg.near h
  exact ⟨_, X', hX', h⟩

/-- The layers in order, then `fin`. -/
def passK (p d : ℕ) (fin : ℕ → List ℕ → Bool) (ss : List Stage) : ℕ → List ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → List ℕ → Bool) (fun ρ X => fin ρ X)
    (fun s _ ih ρ X => stepK p d s ρ X fun ρ' X' => ih ρ' X') ss

theorem passK_near {p d : ℕ} {g : ℝ} (hg : GainNear p d g) {fin : ℕ → List ℕ → Bool}
    {ss : List Stage}
    {ls : List (ProjectedLayer (CapriMini.Paired.Channel 8) (CapriMini.Projected.Inner 16))}
    (hls : List.Forall₂ (fun s l => StageNear p s l.up l.down) ss ls) :
    ∀ {ρ X x}, Near p ρ X x → passK p d fin ss ρ X = true →
      ∃ ρ' X', Near p ρ' X' (ls.foldl (blockMap g) x) ∧ fin ρ' X' = true := by
  induction hls with
  | nil => exact fun hx h => ⟨_, _, hx, h⟩
  | @cons s l ss ls hl _ ih =>
    intro ρ X x hx h
    obtain ⟨ρ', X', hX', h⟩ := stepK_near hl hg hx h
    exact ih hX' h

/-- The digit of the residual gain of four layers. -/
def gainK (p : ℕ) (k : ℕ → Bool) : Bool :=
  rootK (Nat.pow 2 p) (Nat.shiftRight (Nat.pow 2 (Nat.add p p)) 3) fun G =>
    k (Nat.add (Nat.pow 2 (Nat.add p 10)) G)

theorem gainK_spec {p : ℕ} {k : ℕ → Bool} (h : gainK p k = true) :
    ∃ d, GainNear p d (residualGain 4) ∧ k d = true := by
  obtain ⟨G, hG₁, hG₂, hk⟩ := rootK_spec h
  refine ⟨_, ⟨by unfold residualGain; positivity, ?_, ?_⟩, hk⟩
  · unfold residualGain
    rw [div_le_one (Real.sqrt_pos.2 (by norm_num)), Real.le_sqrt (by norm_num) (by norm_num)]
    norm_num
  set q := Nat.shiftRight (Nat.pow 2 (Nat.add p p)) 3
  have hq : q = 4 ^ p / 8 := by
    change (2 ^ (p + p)) >>> 3 = _
    rw [Nat.shiftRight_eq_div_pow, ← two_mul, pow_mul]
    norm_num
  have hg : residualGain 4 = 1 / Real.sqrt 8 := by
    unfold residualGain
    norm_num
  have hd : dec p (p + 10) (Nat.add (Nat.pow 2 (Nat.add p 10)) G) = G / 2 ^ p := by
    simp only [dec, show Nat.pow 2 (Nat.add p 10) = 2 ^ (p + 10) from rfl,
      show Nat.add (2 ^ (p + 10)) G = 2 ^ (p + 10) + G from rfl]
    push_cast
    ring
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have h8 : (0 : ℝ) < Real.sqrt 8 := Real.sqrt_pos.2 (by norm_num)
  have hs8 : Real.sqrt 8 ^ 2 = 8 := Real.sq_sqrt (by norm_num)
  have hlo : (G : ℝ) * Real.sqrt 8 ≤ 2 ^ p := by
    have hn : G * G * 8 ≤ 4 ^ p := by
      have := Nat.div_mul_le_self (4 ^ p) 8
      rw [← hq] at this
      exact (Nat.mul_le_mul_right 8 hG₁).trans this
    have hr : ((G : ℝ) * Real.sqrt 8) ^ 2 ≤ (2 ^ p) ^ 2 := by
      rw [mul_pow, hs8, ← pow_mul, mul_comm p 2, pow_mul]
      norm_num
      exact_mod_cast (by rw [← pow_two] at hn; exact hn : G ^ 2 * 8 ≤ 4 ^ p)
    exact (pow_le_pow_iff_left₀ (by positivity) hp.le two_ne_zero).1 hr
  have hhi : 2 ^ p < ((G : ℝ) + 1) * Real.sqrt 8 := by
    have hn : 4 ^ p < 8 * ((G + 1) * (G + 1)) := by
      have := Nat.lt_mul_div_succ (4 ^ p) (show 0 < 8 by norm_num)
      rw [← hq] at this
      exact this.trans_le (Nat.mul_le_mul_left 8 hG₂)
    have hr : ((2 : ℝ) ^ p) ^ 2 < (((G : ℝ) + 1) * Real.sqrt 8) ^ 2 := by
      rw [mul_pow, hs8, ← pow_mul, mul_comm p 2, pow_mul]
      norm_num
      have : ((4 ^ p : ℕ) : ℝ) < ((8 * ((G + 1) * (G + 1)) : ℕ) : ℝ) := by exact_mod_cast hn
      push_cast at this
      nlinarith
    exact (pow_lt_pow_iff_left₀ hp.le (by positivity) two_ne_zero).1 hr
  have hA : (G : ℝ) / 2 ^ p ≤ 1 / Real.sqrt 8 := by
    rw [div_le_div_iff₀ hp h8]
    linarith
  have hB : 1 / Real.sqrt 8 ≤ ((G : ℝ) + 1) / 2 ^ p := by
    rw [div_le_div_iff₀ h8 hp]
    linarith
  have hu : (0 : ℝ) < 1 / 2 ^ p := by positivity
  have hsplit : ((G : ℝ) + 1) / 2 ^ p = G / 2 ^ p + 1 / 2 ^ p := by ring
  rw [hg, hd, abs_le, ulp]
  constructor <;> linarith

end

end Transformer.Rotate90.CapriMicro.Grid
