module

public import Transformer.Capri.Forward
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Data.Finset.Max

/-!
# Closed choices from frozen Capri logits

Adapt the option-token readout of mini-Jev and OpenJev SGLang
(`r-ms/mini-jev`, `ekzhang/openjev-sglang`, their readout sections).
The caller supplies a nonempty set of distinct token IDs. Condition the
ordinary next-token distribution on the supplied alternatives. This is
the exact-real expression implemented in `experiments/capri/src/choice.rs`.
-/

@[expose] public section

namespace Transformer.Capri.Choice

structure Options (s : Shape) where
  tokens : Finset (Token s)
  nonempty : tokens.Nonempty

variable {s : Shape}

noncomputable def partition (options : Options s) (logits : Token s → ℝ) : ℝ :=
  ∑ token ∈ options.tokens, Real.exp (logits token)

private theorem partition_pos (options : Options s) (logits : Token s → ℝ) :
    0 < partition options logits :=
  Finset.sum_pos (fun token _ => Real.exp_pos (logits token)) options.nonempty

/-- The readout assigns one probability to each allowed token and zero
to every other vocabulary token. -/
noncomputable def probability (options : Options s) (logits : Token s → ℝ) (token : Token s) : ℝ :=
  if token ∈ options.tokens then Real.exp (logits token) / partition options logits else 0

/-- Exactly the allowed tokens receive positive probability. -/
theorem probability_pos_iff (options : Options s) (logits : Token s → ℝ) (token : Token s) :
    0 < probability options logits token ↔ token ∈ options.tokens := by
  by_cases h : token ∈ options.tokens
  · simpa [probability, h] using div_pos (Real.exp_pos (logits token)) (partition_pos options logits)
  · simp [probability, h]

/-- Option probabilities sum to one on the caller's candidate set. -/
theorem sum_probability (options : Options s) (logits : Token s → ℝ) :
    ∑ token ∈ options.tokens, probability options logits token = 1 := by
  calc
    _ = ∑ token ∈ options.tokens, Real.exp (logits token) / partition options logits := by
      apply Finset.sum_congr rfl
      intro token h
      simp [probability, h]
    _ = 1 := by
      rw [← Finset.sum_div]
      exact div_self (partition_pos options logits).ne'

/-- Masking leaves the logit ranking of the allowed answers intact. -/
theorem probability_lt_iff (options : Options s) (logits : Token s → ℝ)
    (a b : Token s) (ha : a ∈ options.tokens) (hb : b ∈ options.tokens) :
    probability options logits a < probability options logits b ↔ logits a < logits b := by
  rw [probability, ite_eq_left ha, probability, ite_eq_left hb,
    div_lt_div_iff_of_pos_right (partition_pos options logits), Real.exp_lt_exp]

/-- Changing logits outside the allowed set cannot affect the readout. -/
theorem probability_congr (options : Options s) (a b : Token s → ℝ)
    (h : ∀ q ∈ options.tokens, a q = b q) :
    probability options a = probability options b := by
  have hp : partition options a = partition options b := by
    unfold partition
    apply Finset.sum_congr rfl
    intro q hq
    rw [h q hq]
  funext q
  by_cases hq : q ∈ options.tokens
  · simp [probability, hq, h q hq, hp]
  · simp [probability, hq]

/-- Restricting an existing readout is conditional normalization from
the same scores. The model's forward pass can be reused for any subset. -/
theorem probability_subset (outer inner : Options s) (logits : Token s → ℝ)
    (h : inner.tokens ⊆ outer.tokens) (q : Token s) (hq : q ∈ inner.tokens) :
    probability inner logits q =
      probability outer logits q / ∑ t ∈ inner.tokens, probability outer logits t := by
  have hs : (∑ t ∈ inner.tokens, probability outer logits t) =
      partition inner logits / partition outer logits := by
    change _ = (∑ t ∈ inner.tokens, Real.exp (logits t)) / partition outer logits
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro t ht
    simp [probability, h ht]
  rw [hs, probability, ite_eq_left hq, probability, ite_eq_left (h hq)]
  field_simp [(partition_pos outer logits).ne', (partition_pos inner logits).ne']

noncomputable def highest (options : Options s) (logits : Token s → ℝ) : ℝ := by
  classical
  exact (options.tokens.image logits).max' (options.nonempty.image logits)

noncomputable def leaders (options : Options s) (logits : Token s → ℝ) : Finset (Token s) := by
  classical
  exact options.tokens.filter (fun t => logits t = highest options logits)

theorem leaders_nonempty (options : Options s) (logits : Token s → ℝ) :
    (leaders options logits).Nonempty := by
  classical
  have mem : highest options logits ∈ options.tokens.image logits :=
    Finset.max'_mem _ _
  obtain ⟨q, hq, h⟩ := Finset.mem_image.mp mem
  exact ⟨q, Finset.mem_filter.mpr ⟨hq, h⟩⟩

structure Response (s : Shape) where
  selected : Token s
  probabilities : Token s → ℝ

/-- Return the distribution and the best token. The lowest token ID wins ties. -/
noncomputable def read (options : Options s) (logits : Token s → ℝ) : Response s :=
  ⟨(leaders options logits).min' (leaders_nonempty options logits), probability options logits⟩

/-- The selected token is allowed, maximizes the logit, and has the least
token ID among the maximizers. -/
theorem read_selected (options : Options s) (logits : Token s → ℝ) :
    (read options logits).selected ∈ options.tokens ∧
      (∀ q ∈ options.tokens, logits q ≤ logits (read options logits).selected) ∧
      (∀ q ∈ options.tokens, logits q = logits (read options logits).selected →
        (read options logits).selected ≤ q) := by
  classical
  have mem : (read options logits).selected ∈ leaders options logits :=
    Finset.min'_mem _ (leaders_nonempty options logits)
  have bounds : (read options logits).selected ∈ options.tokens ∧
      logits (read options logits).selected = highest options logits :=
    Finset.mem_filter.mp mem
  refine ⟨bounds.1, ?_, ?_⟩
  · intro q hq
    rw [bounds.2]
    exact Finset.le_max' _ _ (Finset.mem_image_of_mem logits hq)
  · intro q hq h
    have hl : q ∈ leaders options logits := Finset.mem_filter.mpr ⟨hq, h.trans bounds.2⟩
    exact Finset.min'_le _ _ hl

private def toy : Shape := ⟨4, 1, 16, 1, 10, none⟩
private def two : Options toy := ⟨{0, 1}, ⟨0, by decide⟩⟩
private def one : Options toy := ⟨{1}, ⟨1, by decide⟩⟩

example (z : Token toy → ℝ) :
    probability two z 0 < probability two z 1 ↔ z 0 < z 1 :=
  probability_lt_iff two z 0 1 (by decide) (by decide)

example (z : Token toy → ℝ) :
    probability two z = probability two (fun t => if t = 2 then 43 else z t) := by
  apply probability_congr
  intro q h
  have hne : q ≠ 2 := by
    intro hq
    subst q
    exact (by decide : (2 : Token toy) ∉ two.tokens) h
  simp [hne]

example (z : Token toy → ℝ) :
    probability one z 1 = probability two z 1 / ∑ t ∈ one.tokens, probability two z t :=
  probability_subset two one z (by decide) 1 (by decide)

end Transformer.Capri.Choice
