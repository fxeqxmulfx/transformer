module

import Mathlib.Analysis.Analytic.IsolatedZeros
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
public import Transformer.Grokking.FlatSpectrum.Training.AdamCritical

/-!
# The penalty of AdamW is analytic on every closed orthant

Source: `review/flat_spectrum.md`, items WD13 and WD17. A limit of AdamW with weight decay
`decay > 0` and `ε > 0` is a critical point of `loss + ε Σ h` with the penalty

    h(t) = -|t| - log(1 - decay |t|) / decay = decay t² / 2 + decay² |t|³ / 3 + …   (`adamPenalty`).

The cubic term makes `h` not analytic at `0`. On the half-line where `|t| = sign · t`, for a sign
`±1`, it equals

    h_sign(t) = -sign · t - log(1 - decay · sign · t) / decay   (`signedPenalty`),

which is analytic wherever `decay · sign · t < 1` (`analyticAt_signedPenalty`), so in particular on
the whole open box `decay |t| < 1`, across `0`. Its derivative is
`decay t / (1 - decay · sign · t)`, because `sign² = 1` (`hasDerivAt_signedPenalty`). On the
half-line this is `h'(t) = decay t / (1 - decay |t|)`; at `t = 0` both derivatives are `0`. Hence
the value and the derivative of `h` and `h_sign` agree on the closed half-line, its end point `0`
included.

In `ℝ^ι` the closed orthant of a choice of signs is the set where `|x i| = sign i · x i` for all
`i` (`closedOrthant`). The orthants are closed, there are `2 ^ |ι|` of them, and they cover the
space (`exists_mem_closedOrthant`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.FlatSpectrum.Training

/-- The analytic extension `-sign · t - log(1 - decay · sign · t) / decay` of the penalty of AdamW
from the half-line `|t| = sign · t` (`review/flat_spectrum.md`, item WD17). -/
noncomputable def signedPenalty (decay : ℝ) (sign : ℤˣ) (entry : ℝ) : ℝ :=
  -(((sign : ℤ) : ℝ) * entry) - Real.log (1 - decay * (((sign : ℤ) : ℝ) * entry)) / decay

/-- A sign times a number is at most its absolute value. -/
lemma sign_mul_le_abs (sign : ℤˣ) (entry : ℝ) : ((sign : ℤ) : ℝ) * entry ≤ |entry| := by
  rcases Int.units_eq_one_or sign with rfl | rfl
  · simpa using le_abs_self entry
  · simpa using neg_abs_le entry |> neg_le.1

/-- Every number has a sign `±1` with `|t| = sign · t`; at `0` both signs serve. -/
lemma exists_abs_eq_sign_mul (entry : ℝ) : ∃ sign : ℤˣ, |entry| = ((sign : ℤ) : ℝ) * entry := by
  rcases le_total 0 entry with nonnegative | nonpositive
  · exact ⟨1, by simp [abs_of_nonneg nonnegative]⟩
  · exact ⟨-1, by simp [abs_of_nonpos nonpositive]⟩

/-- **On its half-line the extension is the penalty.** -/
lemma signedPenalty_eq_adamPenalty {decay entry : ℝ} {sign : ℤˣ}
    (side : |entry| = ((sign : ℤ) : ℝ) * entry) :
    signedPenalty decay sign entry = adamPenalty decay entry := by
  rw [signedPenalty, adamPenalty, side]

/-- **The extension is analytic** wherever `decay · sign · t < 1`, so also across `t = 0`. -/
theorem analyticAt_signedPenalty {decay entry : ℝ} {sign : ℤˣ}
    (inside : decay * (((sign : ℤ) : ℝ) * entry) < 1) :
    AnalyticAt ℝ (signedPenalty decay sign) entry := by
  have linear : AnalyticAt ℝ (fun nearby : ℝ => ((sign : ℤ) : ℝ) * nearby) entry :=
    analyticAt_const.fun_mul analyticAt_id
  exact linear.fun_neg.fun_sub (((analyticAt_const.fun_sub (analyticAt_const.fun_mul linear)).log
    (sub_pos.2 inside)).div_const)

/-- **The derivative of the extension** is `decay t / (1 - decay · sign · t)`, since
`sign² = 1`. -/
theorem hasDerivAt_signedPenalty {decay entry : ℝ} {sign : ℤˣ} (decay_pos : 0 < decay)
    (inside : decay * (((sign : ℤ) : ℝ) * entry) < 1) :
    HasDerivAt (signedPenalty decay sign)
      (decay * entry / (1 - decay * (((sign : ℤ) : ℝ) * entry))) entry := by
  have square : ((sign : ℤ) : ℝ) * ((sign : ℤ) : ℝ) = 1 := by
    rcases Int.units_eq_one_or sign with rfl | rfl <;> norm_num
  have positive : 0 < 1 - decay * (((sign : ℤ) : ℝ) * entry) := sub_pos.2 inside
  have linear : HasDerivAt (fun nearby : ℝ => ((sign : ℤ) : ℝ) * nearby)
      (((sign : ℤ) : ℝ) * 1) entry := (hasDerivAt_id' entry).const_mul _
  have logarithm := (((linear.const_mul decay).const_sub 1).log positive.ne').div_const decay
  refine (linear.fun_neg.fun_sub logarithm).congr_deriv ?_
  have nonzero : 1 - ((sign : ℤ) : ℝ) * decay * entry ≠ 0 := by
    convert positive.ne' using 1; ring
  field_simp
  linear_combination decay * entry * square

/-- **The penalty itself is not analytic at `0`** for weight decay `decay > 0`: this is why the
gradient inequality is proved orthant by orthant. An analytic penalty would agree near `0` with
its extension from the right half-line, but at `t < 0` the slopes `decay t / (1 + decay t)` and
`decay t / (1 - decay t)` differ. -/
theorem not_analyticAt_adamPenalty_zero {decay : ℝ} (decay_pos : 0 < decay) :
    ¬ AnalyticAt ℝ (adamPenalty decay) 0 := by
  intro analytic
  have extension : AnalyticAt ℝ (signedPenalty decay 1) 0 := analyticAt_signedPenalty (by simp)
  have right : ∃ᶠ entry in 𝓝[≠] (0 : ℝ), adamPenalty decay entry = signedPenalty decay 1 entry := by
    refine Frequently.filter_mono (f := 𝓝[>] (0 : ℝ)) (Eventually.frequently ?_)
      (nhdsWithin_mono _ fun entry positive => (Set.mem_Ioi.1 positive).ne')
    filter_upwards [self_mem_nhdsWithin] with entry positive
    exact (signedPenalty_eq_adamPenalty (by simp [abs_of_pos (Set.mem_Ioi.1 positive)])).symm
  have same := (analytic.frequently_eq_iff_eventually_eq extension).1 right
  have small : ∀ᶠ entry : ℝ in 𝓝 0, decay * |entry| < 1 := by
    refine ContinuousAt.eventually_lt (by fun_prop) continuousAt_const ?_
    simp
  obtain ⟨entry, ⟨near, inside⟩, negative⟩ :=
    (((same.eventually_nhds.and small).filter_mono nhdsWithin_le_nhds).and
      (self_mem_nhdsWithin : Set.Iio (0 : ℝ) ∈ 𝓝[<] 0)).exists
  have agree : signedPenalty decay 1 =ᶠ[𝓝 entry] adamPenalty decay := EventuallyEq.symm near
  have negative : entry < 0 := negative
  have below : decay * entry < 0 := mul_neg_of_pos_of_neg decay_pos negative
  have slopes := ((hasDerivAt_adamPenalty decay_pos inside).congr_of_eventuallyEq agree).unique
    (hasDerivAt_signedPenalty (sign := 1) decay_pos (by simpa using below.trans one_pos))
  rw [abs_of_neg negative] at slopes inside
  simp only [Units.val_one, Int.cast_one, one_mul] at slopes
  rw [div_eq_div_iff (by linarith) (by linarith)] at slopes
  nlinarith

variable {ι : Type*}

/-- The closed orthant of a choice of signs: the points with `|x i| = sign i · x i` for all `i`. -/
def closedOrthant (signs : ι → ℤˣ) : Set (EuclideanSpace ℝ ι) :=
  {point | ∀ coordinate, |point coordinate| = ((signs coordinate : ℤ) : ℝ) * point coordinate}

/-- **The closed orthants cover the space.** -/
theorem exists_mem_closedOrthant (point : EuclideanSpace ℝ ι) :
    ∃ signs : ι → ℤˣ, point ∈ closedOrthant signs :=
  Classical.axiomOfChoice fun coordinate => exists_abs_eq_sign_mul (point coordinate)

/-- A closed orthant is a closed set. -/
theorem isClosed_closedOrthant (signs : ι → ℤˣ) : IsClosed (closedOrthant signs) := by
  rw [closedOrthant, Set.ofPred_forall]
  refine isClosed_iInter fun coordinate => isClosed_eq ?_ ?_
  · exact (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).abs
  · exact continuous_const.mul (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate)

/-! The witnesses: weight decay `1`, the sign `-1` and the entry `-1/2`, where the extension is
`-1/2 - log(1/2)`; and across the end point, the entry `1/2` outside the half-line of `-1`. -/

example : signedPenalty 1 (-1) (-1 / 2) = adamPenalty 1 (-1 / 2) :=
  signedPenalty_eq_adamPenalty (by norm_num [abs_of_neg])

example := analyticAt_signedPenalty (decay := 1) (entry := 1 / 2) (sign := -1) (by norm_num)

example := hasDerivAt_signedPenalty (decay := 1) (entry := 1 / 2) (sign := -1) one_pos
  (by norm_num)

example := not_analyticAt_adamPenalty_zero (decay := 1) one_pos

end Transformer.Grokking.Protocol.AdamConvergence
