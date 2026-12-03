module

public import Transformer.Grokking.AdamW.PeriodicWindowDerivative

/-!
# Enclosing periodic first moments from selected windows

Source: `review/flat_spectrum.md`, *Checking two native minibatch windows*.
An exponential first moment stays in the input interval. A finite window
scales that interval by the power of the retained memory coefficient.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset Set

/-- A periodic first moment lies in the same interval as all of its inputs. -/
theorem periodicMoment_mem_Icc {p : ℕ} (hp : 0 < p) {β lower upper : ℝ}
    (hβ : 0 ≤ β) (hβ' : β < 1) {g : ℕ → ℝ} (hg : Function.Periodic g p)
    (hbound : ∀ t, g t ∈ Icc lower upper) (t : ℕ) :
    periodicMoment β p g t ∈ Icc lower upper := by
  rw [periodicMoment_eq_weighted_sum hp hβ hβ' hg]
  let w := periodicMomentWeight β p
  have hw (k : ℕ) : 0 ≤ w k :=
    div_nonneg (mul_nonneg (sub_nonneg.mpr hβ'.le) (pow_nonneg hβ _))
      (bias_correction_positive β p hβ hβ' hp).le
  have hsum : ∑ k ∈ range p, w k = 1 := sum_periodicMomentWeight_eq_one hp hβ hβ'
  constructor
  · calc
      lower = (∑ k ∈ range p, w k) * lower := by rw [hsum, one_mul]
      _ = ∑ k ∈ range p, w k * lower := sum_mul _ _ _
      _ ≤ _ := sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hbound (t + k)).1 (hw k)
  · calc
      _ ≤ ∑ k ∈ range p, w k * upper := sum_le_sum fun k _ =>
        mul_le_mul_of_nonneg_left (hbound (t + k)).2 (hw k)
      _ = (∑ k ∈ range p, w k) * upper := (sum_mul _ _ _).symm
      _ = upper := by rw [hsum, one_mul]

/-- At the end of a selected window the inherited periodic moment contributes
at most the original input interval multiplied by `β ^ length`. -/
theorem periodicMoment_mem_Icc_of_selected_window {p : ℕ} (hp : 0 < p) {β lower upper : ℝ}
    (hβ : 0 ≤ β) (hβ' : β < 1) {g : ℕ → ℝ} (hg : Function.Periodic g p)
    (hbound : ∀ t, g t ∈ Icc lower upper) (start length : ℕ) :
    let observed := momentAt β (fun j => g (start + j)) 0 length
    periodicMoment β p g (start + length) ∈
      Icc (observed + β ^ length * lower) (observed + β ^ length * upper) := by
  dsimp only
  have he := moment_initial_difference β (fun j => g (start + j)) (periodicMoment β p g start) 0 length
  have hcontinue : periodicMoment β p g (start + length) =
      momentAt β (fun j => g (start + j)) (periodicMoment β p g start) length :=
    moment_continue β _ g start length
  rw [← hcontinue, sub_zero, sub_eq_iff_eq_add] at he
  rw [he, add_comm (β ^ length * periodicMoment β p g start)]
  have hstart := periodicMoment_mem_Icc hp hβ hβ' hg hbound start
  exact ⟨add_le_add_right (mul_le_mul_of_nonneg_left hstart.1 (pow_nonneg hβ _)) _,
    add_le_add_right (mul_le_mul_of_nonneg_left hstart.2 (pow_nonneg hβ _)) _⟩

example : periodicMoment (9 / 10) 1 (fun _ => (1 : ℝ)) 2 ∈ Icc (0 : ℝ) 2 :=
  periodicMoment_mem_Icc (by decide) (by norm_num) (by norm_num) (fun _ => rfl)
    (fun _ => by norm_num [Set.mem_Icc]) 2

end Transformer.Grokking.AdamW
