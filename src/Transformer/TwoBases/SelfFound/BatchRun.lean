module

public import Mathlib.Probability.ProductMeasure

/-!
# A run on independent draws, and how likely it is to leave a set

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, where every update draws
its windows anew. Here the draws are independent, which is a model of that generator.

* `drawnRun step start draws`: the run whose step number `n` is `step n`, a function of where the
  run is and of the draw number `n`.
* `leaves_le`: a number `price n x` is given for every step and place. It is at least `1` wherever
  the run has left the set `good`, and inside its mean over the next draw does not rise. Then the
  run leaves `good` within the given number of steps with probability at most `price 0 start`.
* `leaves_ever_le`: the same for all steps at once.

This is Ville's inequality for a run that is a function of independent draws from countably many
values, proved by going one step back at a time. No filtration is needed.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open MeasureTheory Filter
open scoped ENNReal

variable {place draw : Type*}

/-- **A run on draws**: step `n` sees the draw `n`. -/
def drawnRun (step : ℕ → place → draw → place) (start : place) (draws : ℕ → draw) : ℕ → place
  | 0 => start
  | count + 1 => step count (drawnRun step start draws count) (draws count)

/-- The rest of a run after its first step is a run on the rest of the draws. -/
lemma drawnRun_succ (step : ℕ → place → draw → place) (start : place) (draws : ℕ → draw)
    (count : ℕ) : drawnRun step start draws (count + 1) =
      drawnRun (fun later => step (later + 1)) (step 0 start (draws 0))
        (fun later => draws (later + 1)) count := by
  induction count with
  | zero => rfl
  | succ count previous =>
    rw [drawnRun, previous]
    rfl

variable [MeasurableSpace draw]

/-- One draw before a sequence of draws. -/
def beforeDraws (pair : draw × (ℕ → draw)) : ℕ → draw
  | 0 => pair.1
  | later + 1 => pair.2 later

lemma measurable_beforeDraws : Measurable (beforeDraws (draw := draw)) :=
  Measurable.of_eval fun later => by
    cases later with
    | zero => exact measurable_fst
    | succ later => exact (measurable_pi_apply later).comp measurable_snd

/-- **One draw before independent draws gives independent draws.** -/
lemma map_beforeDraws (law : Measure draw) [IsProbabilityMeasure law] :
    (law.prod (Measure.infinitePi fun _ : ℕ => law)).map beforeDraws =
      Measure.infinitePi fun _ : ℕ => law := by
  refine Measure.eq_infinitePi _ fun some sets measurable => ?_
  classical
  rw [Measure.map_apply measurable_beforeDraws (MeasurableSet.pi some.countable_toSet
    measurable)]
  have box : beforeDraws ⁻¹' (Set.pi (some : Set ℕ) sets) =
      (if 0 ∈ some then sets 0 else Set.univ) ×ˢ
        Set.pi ((some.erase 0).image Nat.pred : Finset ℕ) fun later => sets (later + 1) := by
    ext ⟨first, rest⟩
    simp only [Set.mem_preimage, Set.mem_pi, Finset.mem_coe, Set.mem_prod, Finset.mem_image,
      Finset.mem_erase]
    constructor
    · intro inside
      refine ⟨?_, ?_⟩
      · split_ifs with member
        exacts [inside 0 member, Set.mem_univ _]
      · rintro _ ⟨later, ⟨positive, member⟩, rfl⟩
        obtain ⟨before, rfl⟩ := Nat.exists_eq_succ_of_ne_zero positive
        exact inside _ member
    · rintro ⟨one, others⟩ later member
      cases later with
      | zero => rwa [ite_eq_left member] at one
      | succ later => exact others later ⟨later + 1, ⟨later.succ_ne_zero, member⟩, rfl⟩
  have split : ∏ later ∈ (some.erase 0).image Nat.pred, law (sets (later + 1)) =
      ∏ later ∈ some.erase 0, law (sets later) := by
    rw [Finset.prod_image fun one member other member' same => ?_]
    · refine Finset.prod_congr rfl fun later member => ?_
      rw [Nat.pred_eq_sub_one, Nat.sub_add_cancel
        (Nat.one_le_iff_ne_zero.mpr (Finset.ne_of_mem_erase member))]
    · have first := Finset.ne_of_mem_erase member
      have second := Finset.ne_of_mem_erase member'
      simp only [Nat.pred_eq_sub_one] at same
      omega
  rw [box, Measure.prod_prod, Measure.infinitePi_pi _ fun later member => by
    obtain ⟨before, inside, rfl⟩ := Finset.mem_image.mp member
    rw [Nat.pred_eq_sub_one, Nat.sub_add_cancel
      (Nat.one_le_iff_ne_zero.mpr (Finset.ne_of_mem_erase inside))]
    exact measurable before (Finset.mem_of_mem_erase inside), split]
  split_ifs with member
  · exact Finset.mul_prod_erase some (fun later => law (sets later)) member
  · rw [measure_univ, one_mul, Finset.erase_eq_of_notMem member]

variable [Countable draw] [MeasurableSingletonClass draw]

/-- Where a run on countably many values is after some steps is seen by an event. -/
lemma measurableSet_drawnRun (step : ℕ → place → draw → place) (start : place) (count : ℕ)
    (set : Set place) : MeasurableSet {draws | drawnRun step start draws count ∈ set} := by
  have depends : ∃ last : (Fin count → draw) → place, ∀ draws : ℕ → draw,
      drawnRun step start draws count = last fun past => draws past := by
    induction count with
    | zero => exact ⟨fun _ => start, fun _ => rfl⟩
    | succ count previous =>
      obtain ⟨last, same⟩ := previous
      exact ⟨fun seen => step count (last fun past => seen past.castSucc) (seen (Fin.last count)),
        fun draws => by rw [drawnRun, same]; rfl⟩
  obtain ⟨last, same⟩ := depends
  have finite : Measurable fun (draws : ℕ → draw) (past : Fin count) => draws past :=
    Measurable.of_eval fun past => measurable_pi_apply _
  simp only [same]
  exact finite (Set.to_countable (last ⁻¹' set)).measurableSet

/-- The run has left the set at some step up to the given one. -/
def LeavesBy (step : ℕ → place → draw → place) (start : place) (good : Set place) (last : ℕ) :
    Set (ℕ → draw) :=
  {draws | ∃ count ≤ last, drawnRun step start draws count ∉ good}

lemma measurableSet_leavesBy (step : ℕ → place → draw → place) (start : place) (good : Set place)
    (last : ℕ) : MeasurableSet (LeavesBy step start good last) := by
  have union : LeavesBy step start good last =
      ⋃ count ∈ Set.Iic last, {draws | drawnRun step start draws count ∈ goodᶜ} := by
    ext draws
    simp [LeavesBy]
  rw [union]
  exact MeasurableSet.biUnion (Set.to_countable _)
    fun count _ => measurableSet_drawnRun step start count _

/-- **How likely a run on independent draws is to leave a set within a number of steps.** The price
is at least `1` wherever the run is outside, and inside its mean over the next draw does not rise.
Then the probability is at most the price of the start. -/
theorem leaves_le (law : Measure draw) [IsProbabilityMeasure law] {good : Set place} {last : ℕ}
    {step : ℕ → place → draw → place} {price : ℕ → place → ℝ≥0∞} (start : place)
    (outside : ∀ count ≤ last, ∀ here ∉ good, 1 ≤ price count here)
    (inside : ∀ count < last, ∀ here ∈ good,
      ∫⁻ next, price (count + 1) (step count here next) ∂law ≤ price count here) :
    Measure.infinitePi (fun _ : ℕ => law) (LeavesBy step start good last) ≤ price 0 start := by
  induction last generalizing step price start with
  | zero =>
    by_cases member : start ∈ good
    · have never : LeavesBy step start good 0 = ∅ := by
        ext draws
        simp [LeavesBy, drawnRun, member]
      rw [never, measure_empty]
      exact zero_le
    · exact prob_le_one.trans (outside 0 le_rfl start member)
  | succ last previous =>
    by_cases member : start ∈ good
    · rw [← map_beforeDraws, Measure.map_apply measurable_beforeDraws
        (measurableSet_leavesBy step start good _), Measure.prod_apply
          (measurable_beforeDraws (measurableSet_leavesBy step start good _))]
      refine le_trans (lintegral_mono fun next => ?_) (inside 0 last.succ_pos start member)
      have rest : Prod.mk next ⁻¹' (beforeDraws ⁻¹' LeavesBy step start good (last + 1)) =
          LeavesBy (fun later => step (later + 1)) (step 0 start next) good last := by
        ext draws
        constructor
        · rintro ⟨count, early, left⟩
          cases count with
          | zero => exact absurd member left
          | succ count =>
            rw [drawnRun_succ] at left
            exact ⟨count, Nat.succ_le_succ_iff.mp early, left⟩
        · rintro ⟨count, early, left⟩
          refine ⟨count + 1, Nat.succ_le_succ early, ?_⟩
          rw [drawnRun_succ]
          exact left
      rw [rest]
      exact previous (price := fun count => price (count + 1)) _
        (fun count early => outside _ (Nat.succ_le_succ early))
        fun count early => inside _ (Nat.succ_lt_succ early)
    · exact prob_le_one.trans (outside 0 (Nat.zero_le _) start member)

/-- **How likely a run on independent draws is ever to leave a set**, when the price is as in
`leaves_le` at all steps. -/
theorem leaves_ever_le (law : Measure draw) [IsProbabilityMeasure law] {good : Set place}
    {step : ℕ → place → draw → place} {price : ℕ → place → ℝ≥0∞} (start : place)
    (outside : ∀ count, ∀ here ∉ good, 1 ≤ price count here)
    (inside : ∀ count, ∀ here ∈ good,
      ∫⁻ next, price (count + 1) (step count here next) ∂law ≤ price count here) :
    Measure.infinitePi (fun _ : ℕ => law)
      {draws | ∃ count, drawnRun step start draws count ∉ good} ≤ price 0 start := by
  have union : {draws | ∃ count, drawnRun step start draws count ∉ good} =
      ⋃ last, LeavesBy step start good last := by
    ext draws
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion]
    exact ⟨fun ⟨count, left⟩ => ⟨count, count, le_rfl, left⟩,
      fun ⟨_, count, _, left⟩ => ⟨count, left⟩⟩
  have grows : Monotone (LeavesBy step start good) :=
    fun first second order draws ⟨count, early, left⟩ => ⟨count, early.trans order, left⟩
  rw [union]
  exact le_of_tendsto' (tendsto_measure_iUnion_atTop grows) fun last => leaves_le law start
    (fun count _ => outside count) fun count _ => inside count

end Transformer.TwoBases.SelfFound
