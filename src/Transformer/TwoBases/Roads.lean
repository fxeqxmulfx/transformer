module

public import Transformer.TwoBases.Clocks

/-!
# The two roads as a symmetry: what a clock knows of a pair it never saw

Source: `experiments/capri_milli_mixed/README.md`, § *The switch to the clock*, on the model of the
Field Notes note *Capri-Milli computes a / b + c in two bases*. Write `z x c q` for the score of the
candidate `q` on the pair `(x, c)` of the quotient and the shift, with answer `x + c`, over a finite
abelian group `G` (`ZMod 97` in the note). The group `G × G` moves a pair by `(i, j)` and its
candidate by `i + j`, so that the answer moves along.

* `shiftInvariant_iff`: the scores that no such move changes are the additive clocks
  `F(q − x − c)`, and no others.
* `right_of_right`: scores that are a clock and right on one pair are right on every pair.
* `exists_same_on_seen`: the seen pairs alone say nothing of the hidden ones of scores in general:
  other scores, the same on every seen pair, are wrong on every hidden one.
* `clockPart`, `clockPart_eq`, `clockPart_eq_self`: the mean over the moves (the Reynolds operator)
  is a clock, the mean score at each distance from the answer, and leaves a clock as it is.
* `sum_nonClock_mul`: what it leaves over, the table of the pairs and all else, is orthogonal to
  every clock, so the shares of the two in the scores' square add up to 1.
* `sum_lift_nonClock`, `mean_lift_hidden`: the part that is no clock lifts the answers by 0 in all.
  What it lifts the answers of the seen pairs by, it sinks those of the hidden pairs by, as many
  times more as the hidden pairs are fewer.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {G : Type*} [AddCommGroup G]

/-- The scores that no move `(x, c, q) ↦ (x + i, c + j, q + i + j)` changes. -/
def ShiftInvariant (z : G → G → G → ℝ) : Prop :=
  ∀ i j x c q, z (x + i) (c + j) (q + i + j) = z x c q

/-- The scores are right on the pair `(x, c)`: its answer beats every other candidate. -/
def RightOn (z : G → G → G → ℝ) (x c : G) : Prop := ∀ q, q ≠ x + c → z x c q < z x c (x + c)

/-- **The scores that no move changes are the clocks** `F(q − x − c)`. -/
theorem shiftInvariant_iff (z : G → G → G → ℝ) :
    ShiftInvariant z ↔ ∃ F : G → ℝ, ∀ x c q, z x c q = F (q - x - c) := by
  constructor
  · intro h
    refine ⟨fun d => z 0 0 d, fun x c q => ?_⟩
    have hmove := h x c 0 0 (q - x - c)
    rwa [zero_add, zero_add, sub_right_comm, sub_add_cancel, sub_add_cancel,
      sub_right_comm] at hmove
  · rintro ⟨F, hF⟩ i j x c q
    rw [hF, hF]
    congr 1
    abel

/-- **A clock right on one pair is right on every pair**, seen or hidden. -/
theorem right_of_right {z : G → G → G → ℝ} (hz : ShiftInvariant z) {x c : G} (h : RightOn z x c)
    (x' c' : G) : RightOn z x' c' := by
  obtain ⟨F, hF⟩ := (shiftInvariant_iff z).mp hz
  intro q hq
  have hne : q - x' - c' + (x + c) ≠ x + c := by
    intro h'
    rw [add_eq_right, sub_sub, sub_eq_zero] at h'
    exact hq h'
  have hlt := h _ hne
  rw [hF, hF] at hlt ⊢
  have e1 : q - x' - c' + (x + c) - x - c = q - x' - c' := by abel
  have e2 : x + c - x - c = x' + c' - x' - c' := by abel
  rwa [e1, e2] at hlt

/-- **The seen pairs say nothing of the hidden ones**: for any scores and any set of seen pairs there
are scores, the same on every seen pair, that are wrong on every hidden one. -/
theorem exists_same_on_seen [Nontrivial G] (z : G → G → G → ℝ) (seen : Set (G × G)) :
    ∃ z' : G → G → G → ℝ, (∀ x c, (x, c) ∈ seen → z' x c = z x c) ∧
      ∀ x c, (x, c) ∉ seen → ¬ RightOn z' x c := by
  classical
  refine ⟨fun x c q => if (x, c) ∈ seen then z x c q else 0, fun x c h => by simp [h], ?_⟩
  intro x c h hright
  obtain ⟨q, hq⟩ := exists_ne (x + c)
  simpa [h] using hright q hq

variable [Fintype G]

/-- The mean of the scores over the moves of their triple: the Reynolds operator. -/
noncomputable def clockPart (z : G → G → G → ℝ) (x c q : G) : ℝ :=
  (∑ i, ∑ j, z (x + i) (c + j) (q + i + j)) / (Fintype.card G : ℝ) ^ 2

/-- **The mean over the moves is the mean score at each distance from the answer.** -/
theorem clockPart_eq (z : G → G → G → ℝ) (x c q : G) :
    clockPart z x c q = (∑ i, ∑ j, z i j (q - x - c + i + j)) / (Fintype.card G : ℝ) ^ 2 := by
  rw [clockPart]
  congr 1
  refine Fintype.sum_equiv (Equiv.addLeft x) _ _ fun i => ?_
  refine Fintype.sum_equiv (Equiv.addLeft c) _ _ fun j => ?_
  simp only [Equiv.coe_addLeft]
  congr 1
  abel

/-- The mean over the moves is a clock. -/
theorem shiftInvariant_clockPart (z : G → G → G → ℝ) : ShiftInvariant (clockPart z) :=
  (shiftInvariant_iff _).mpr ⟨fun d => (∑ i, ∑ j, z i j (d + i + j)) / (Fintype.card G : ℝ) ^ 2,
    fun x c q => clockPart_eq z x c q⟩

/-- The mean over the moves leaves a clock as it is. -/
theorem clockPart_eq_self {z : G → G → G → ℝ} (hz : ShiftInvariant z) : clockPart z = z := by
  funext x c q
  have hcard : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [clockPart, hz _ _ x c q, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

/-- **What is no clock is orthogonal to every clock**, so the two parts' squares add up. -/
theorem sum_nonClock_mul (z : G → G → G → ℝ) {w : G → G → G → ℝ} (hw : ShiftInvariant w) :
    ∑ x, ∑ c, ∑ q, (z x c q - clockPart z x c q) * w x c q = 0 := by
  obtain ⟨F, hF⟩ := (shiftInvariant_iff w).mp hw
  have hcard : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  -- The candidates by their distance `d` from the answer.
  have move : ∀ f : G → G → G → ℝ,
      ∑ x, ∑ c, ∑ q, f x c q = ∑ d, ∑ x, ∑ c, f x c (d + x + c) := by
    intro f
    calc ∑ x, ∑ c, ∑ q, f x c q = ∑ x, ∑ c, ∑ d, f x c (d + x + c) := by
          refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun c _ => ?_
          rw [← Equiv.sum_comp (Equiv.addRight (x + c)) (f x c)]
          exact Finset.sum_congr rfl fun d _ => by simp [add_assoc]
      _ = ∑ x, ∑ d, ∑ c, f x c (d + x + c) :=
          Finset.sum_congr rfl fun x _ => Finset.sum_comm
      _ = ∑ d, ∑ x, ∑ c, f x c (d + x + c) := Finset.sum_comm
  rw [move]
  refine Finset.sum_eq_zero fun d _ => ?_
  have e : ∀ x c : G, d + x + c - x - c = d := fun x c => by abel
  simp only [hF, e, clockPart_eq, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- **The part that is no clock lifts the answers by 0 in all.** -/
theorem sum_lift_nonClock (z : G → G → G → ℝ) :
    ∑ x, ∑ c, (z x c (x + c) - clockPart z x c (x + c)) = 0 := by
  have hcard : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have e : ∀ x c : G, x + c - x - c = 0 := fun x c => by abel
  simp only [clockPart_eq, e, zero_add, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- **What the part that is no clock lifts the seen answers by, it sinks the hidden ones by**: its
mean lift over the hidden pairs is minus its mean lift over the seen ones, times the number of seen
pairs to a hidden one. -/
theorem mean_lift_hidden [DecidableEq G] (z : G → G → G → ℝ) (seen : Finset (G × G))
    (hhidden : seenᶜ.Nonempty) (hseen : seen.Nonempty) :
    (∑ p ∈ seenᶜ, (z p.1 p.2 (p.1 + p.2) - clockPart z p.1 p.2 (p.1 + p.2))) / (seenᶜ.card : ℝ) =
      -((seen.card : ℝ) / (seenᶜ.card : ℝ)) *
        ((∑ p ∈ seen, (z p.1 p.2 (p.1 + p.2) - clockPart z p.1 p.2 (p.1 + p.2))) /
          (seen.card : ℝ)) := by
  have hh : (seenᶜ.card : ℝ) ≠ 0 := by exact_mod_cast hhidden.card_pos.ne'
  have hs : (seen.card : ℝ) ≠ 0 := by exact_mod_cast hseen.card_pos.ne'
  have htotal := Finset.sum_add_sum_compl seen
    fun p : G × G => z p.1 p.2 (p.1 + p.2) - clockPart z p.1 p.2 (p.1 + p.2)
  rw [← Finset.univ_product_univ, Finset.sum_product, sum_lift_nonClock] at htotal
  field_simp
  linarith

/-- The clock that is 1 at the answer and 0 elsewhere, modulo 97. -/
def spike (x c q : ZMod 97) : ℝ := if q - x - c = 0 then 1 else 0

lemma shiftInvariant_spike : ShiftInvariant spike :=
  (shiftInvariant_iff _).mpr ⟨fun d => if d = 0 then 1 else 0, fun _ _ _ => rfl⟩

lemma rightOn_spike_zero : RightOn spike 0 0 := by
  intro q hq
  have h0 : q ≠ 0 := by simpa using hq
  simp [spike, h0]

/-- The spike is right on the pair `(0, 0)`, so it is right on `(3, 5)`. -/
example : RightOn spike 3 5 := right_of_right shiftInvariant_spike rightOn_spike_zero 3 5

/-- The spike is its own mean over the moves. -/
example : clockPart spike = spike := clockPart_eq_self shiftInvariant_spike

/-- Any scores less their clock part are orthogonal to the spike. -/
example (z : ZMod 97 → ZMod 97 → ZMod 97 → ℝ) :
    ∑ x, ∑ c, ∑ q, (z x c q - clockPart z x c q) * spike x c q = 0 :=
  sum_nonClock_mul z shiftInvariant_spike

/-- With one hidden pair, modulo 97, its answer sinks by 9,408 times what the seen ones rise by. -/
example (z : ZMod 97 → ZMod 97 → ZMod 97 → ℝ) :
    (∑ p ∈ ({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ,
      (z p.1 p.2 (p.1 + p.2) - clockPart z p.1 p.2 (p.1 + p.2))) /
        ((({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ).card : ℝ) =
      -((({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)).card : ℝ) /
        ((({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97))ᶜ).card : ℝ)) *
        ((∑ p ∈ ({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)),
          (z p.1 p.2 (p.1 + p.2) - clockPart z p.1 p.2 (p.1 + p.2))) /
            (({(0, 0)}ᶜ : Finset (ZMod 97 × ZMod 97)).card : ℝ)) :=
  mean_lift_hidden z _ (by simp) ⟨(1, 0), by simp [show (1 : ZMod 97) ≠ 0 by decide]⟩

end Transformer.TwoBases
