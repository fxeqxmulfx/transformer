module

public import Transformer.Rotate90.CapriNano.SmallNet

/-!
# Closed instances on the initial state

The shuffle of two positions, the rotations by `π / 2 ^ n`, a radius, and the
first row of the table of the run with seed 421, at 64 fractional bits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW Transformer.Rotate90.Reference

noncomputable section

/-! ## Shuffles -/

example : packF 16 3 (fun i => i % 8) / 2 ^ (16 * 1) = packF 16 2 fun k => (k + 1) % 8 :=
  packF_div (n := 3) (f := fun i => i % 8) (fun i => (Nat.mod_lt i (by norm_num)).trans (by norm_num)) 1

example : slotN (packF 16 3 fun i => i % 8) 2 = 2 :=
  slotN_packF (n := 3) (f := fun i => i % 8) (fun i => (Nat.mod_lt i (by norm_num)).trans (by norm_num)) (by norm_num)

example : orderFn (Vector.ofFn id : Vector (Fin 2) 2) 5 < 65536 := orderFn_lt (by norm_num) _ 5

example : orderFn (Vector.ofFn id : Vector (Fin 2) 2) 1 = ((Vector.ofFn id : Vector (Fin 2) 2).get ⟨1, by norm_num⟩).val :=
  orderFn_of_lt _ (by norm_num)

example : true = true := mixK_spec (z := 5) (k := fun _ => true) (by decide +kernel)

example : ∃ s : Shuffle 2, shufflePrefix 2 le_rfl ⟨421, Vector.ofFn id⟩ = some s ∧ ∃ N', PackedOrder 2 N' s.order ∧ true = true :=
  shuffleK_spec (n := 2) (by norm_num) 1 (st := 421) (N := 65536) le_rfl (k := fun _ _ => true)
    (by unfold PackedOrder packF; decide +kernel) (by decide +kernel)

example : [1, 2] = ([1, 2].map toSlot).map Fin.val := toSlot_val (by decide)

/-! ## Rotations -/

/-- The rotation by a right angle, in digits. -/
def rightAngle : List ℕ := [2 ^ 74, 2 ^ 74 + 2 ^ 64]

theorem rightAngle_near : RotNear 64 0 0 rightAngle (Real.pi / 2 ^ 1) := by
  rw [pow_one]
  refine ⟨rfl, (digitsOk_spec (n := 2) (e := 74) (by decide +kernel)).2, ?_, ?_⟩
  · change |Real.cos _ - dec 64 (64 + 10) (2 ^ 74)| ≤ _
    rw [Real.cos_pi_div_two]
    norm_num [dec]
  · change |Real.sin _ - dec 64 (64 + 10) (2 ^ 74 + 2 ^ 64)| ≤ _
    rw [Real.sin_pi_div_two, dec_one_small, sub_self, abs_zero, Nat.cast_zero, zero_mul]

/-- Half of a right angle, in digits. -/
def halfAngle : List ℕ := [18902509749303913636996, 18902509749303913636996]

example : ∃ a b, rightAngle = [a, b] ∧ true = true := two_spec (v := rightAngle) (k := fun _ _ => true) rfl

example : RotNear 64 (0 + 8) (0 + 2 * (0 + 8) + 8) halfAngle (Real.pi / 2 ^ 1 / 2) :=
  halfK_spec rightAngle_near (by positivity) (div_le_self Real.pi_pos.le (by norm_num)) (by decide +kernel)

example : RotNear 64 3 4 rightAngle (Real.pi / 2 ^ 1) := rightAngle_near.mono (by norm_num) (by norm_num)

example : ∃ v, RotNear 64 (2 * 0 + 4 * 0 + 1) (2 * 0 + 4 * 0 + 1) v (Real.pi / 2 ^ 1 + Real.pi / 2 ^ 1) ∧ true = true :=
  turnK_spec (by rw [Nat.cast_zero, zero_mul]; exact zero_le_one) rightAngle_near rightAngle_near (k := fun _ => true) (by decide +kernel)

example : RotNear 64 (8 * (0 + 1 + 0)) (64 * (0 + 1 + 0) ^ 2) halfAngle (Real.pi / 2 ^ (1 + 1 + 0)) :=
  chainK_spec [halfAngle] (n := 1) (m := 0) rightAngle_near (by decide +kernel) 0 (by norm_num)

example : ∃ v, RotNear 64 (2 ^ 1 * (0 + 2 ^ 19)) (2 ^ 1 * (0 + 2 ^ 19)) v (Real.pi / 2 ^ 1 + (1 % 2 ^ 1 : ℕ) * (Real.pi / 2 ^ (0 + 1))) ∧
    true = true := by
  refine rotateK_spec (D := 0) (by norm_num) (by norm_num) [rightAngle] (n := 0) (fun i hi => ?_) rfl (by norm_num) rightAngle_near
    (c := fun _ => true) (by decide +kernel)
  obtain rfl : i = 0 := Nat.lt_one_iff.1 hi
  exact rightAngle_near

/-- The rotations by `π / 4` to `π / 2 ^ 23`, in digits. -/
def smallUnits : List (List ℕ) :=
  [[18902509749303913636996, 18902509749303913636996], [18906508500769754984773, 18896525194816668404550],
  [18907558226537440706902, 18893064712720069956972], [18907823849437567462640, 18891274028581077134305],
  [18907890455641181646621, 18890371070309190863347], [18907907119737859499481, 18889918637240397438846],
  [18907911286546387884731, 18889692301404728258700], [18907912328297546289771, 18889579118572369610513],
  [18907912588738400095893, 18889522525291816494546], [18907912653848805061173, 18889494228418491391158],
  [18907912670126418272118, 18889480079952697714368], [18907912674195822322956, 18889473005716159483558],
  [18907912675213173382421, 18889469468597435194045], [18907912675467511150210, 18889467700038016152524],
  [18907912675531095592340, 18889466815758299519667], [18907912675546991702884, 18889466373618440314227],
  [18907912675550965730521, 18889466152548510600381], [18907912675551959237430, 18889466042013545729566],
  [18907912675552207614157, 18889465986746063292423], [18907912675552269708339, 18889465959112322073634],
  [18907912675552285231884, 18889465945295451464213], [18907912675552289112771, 18889465938387016159499]]

theorem small_seed : SeedData 64 8 8 smallUnits := seedK_spec (by decide +kernel)

/-! ## The first row -/

example : |Real.sqrt (-2 * Real.log (((2 ^ 23 : ℕ) : ℝ) / 2 ^ 24)) - (21719381355163562491 : ℕ) * ulp 64| ≤ 2 ^ 25 * ulp 64 ∧
    21719381355163562491 ≤ 2 ^ (64 + 3) :=
  radiusK_spec (N := 8) (s := 8) (by norm_num) (by norm_num) (by decide) (by norm_num) (by norm_num) (by decide +kernel)

/-- The radii of the sixteen pairs in the first row. -/
def smallRadii : List ℕ :=
  [12870048544405464152, 13051916643413354895, 10050525155315722281, 2296842456716405711, 21156337775222113849,
  46299533096448021739, 34368923738267604252, 21659145334811217618, 25208900928532471743, 17994458112998034726,
  6891888715928693870, 36298688472891944712, 8950478184792041493, 9611746865573442662, 25980614577261304030,
  28411313332743866194]

/-- The first row of the table. -/
def smallRow : List ℕ :=
  [18889130874516040137017, 18892665950412558052904, 18889890403221147741773, 18886230679286876877440,
  18891074274194915032596, 18887535504142363059933, 18889198082789043776818, 18889973843782969329801,
  18884686266941002152791, 18887201153087232551315, 18887172748800825939955, 18878120481464775203310,
  18881606128553138917317, 18892937232445962214479, 18888070270041230158691, 18884234101952311210811,
  18893789869663877675205, 18894050863478760069188, 18888093046085805831581, 18885181924198932217234,
  18889777010365513486297, 18887771274269688350216, 18881780210067224581799, 18884641062522819113258,
  18891382658718081557495, 18888311332880416364674, 18887661550715635708960, 18887879011529338045717,
  18883612189768972217204, 18892280310426137634213, 18883366022996338761590, 18893104789381684560599]

theorem small_row : SeedRow 64 0 smallRow := rowStartK_spec small_seed (Rs := smallRadii) (by decide +kernel)

example : EntryNear 64 (2 * 0) 18889130874516040137017 ∧ EntryNear 64 (2 * 0 + 1) 18892665950412558052904 :=
  pairK_spec (N := 8) (s := 8) (D := 30976) (by norm_num) (by norm_num) (by decide) (by norm_num) small_seed.units (by decide)
    (R := 12870048544405464152) (by decide +kernel)

theorem small_rows : SeedRows 64 0 [smallRow] := SeedRows.cons small_row (SeedRows.nil 64 1)

example : SeedRow 64 (0 + 0) smallRow := small_rows.at (i := 0) (by norm_num)

example : ∀ l, l < 4 → SeedRows 64 (97 + 32 * l) (layerAt ⟨0, 0, 0, 0, [], [], 0, 0, []⟩ l).mat :=
  layers_mats (SeedRows.nil 64 97) (SeedRows.nil 64 129) (SeedRows.nil 64 161) (SeedRows.nil 64 193) rfl rfl rfl rfl

end

end Transformer.Rotate90.CapriNano
