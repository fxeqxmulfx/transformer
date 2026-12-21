module

public import Transformer.CapriRL.Defs
public import Transformer.CapriRL.Expected
public import Transformer.CapriRL.Fading
public import Transformer.CapriRL.Mismatch
public import Transformer.CapriRL.Return
public import Transformer.CapriRL.Score

/-!
# Capri-RL: a push on the logits that does not fade

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*
(`experiments/rotate90_analytic/blog/src/capri-rl.ts`). Capri-RL is an attempt to reconstruct
StableReinforce: REINFORCE with a centered score. The note's mathematics, in the order of its
sections:

* `Defs`: the softmax policy, the centered score `log p(a) − Σ_b q(b) · log p(b)`, the λ-return,
  the advantage `2 · (G − V)` and the value target `(outcome + G) / 2`.
* `Score`: the log-partition cancels, so the centered score is linear in the logits with the
  gradient `e_a − q` at all logits; at the logits that drew the action it is REINFORCE, whose
  gradient `e_a − p` moves with the policy (§§ *The log-partition cancels*, *A push that does not
  fade*).
* `Fading`: REINFORCE's push on the drawn logit fades like `e^(−t)` as that logit grows by `t`; the
  centered push stays `1 − q(a)` (§ *A push that does not fade*).
* `Expected`: on the policy that draws, REINFORCE's expected push is the gradient of the expected
  return; the push `e_a − q` averages to 0 under `q`, so a baseline adds no bias, and to `s − q`
  under another sampler `s`, where the baseline biases it (§§ *Why the push climbs*, *The
  baseline, and the distribution that drew the action*).
* `Mismatch`: KL0, `KL(s ‖ q) = 0`, holds exactly when the trainer's `q` is the sampler's `s` (Gibbs'
  inequality); then the baseline adds no bias, and with a baseline `V ≠ 0` any mismatch leaves the
  bias `−V · (s − q)` (§ *KL0: zero mismatch between the sampler and the trainer*).
* `Return`: the λ-return is an average of the later value estimates and the outcome, stays in their
  range, and minus the current value is the discounted sum of the value's later changes; the
  advantage lies in `[−2, 2]` and the value target in `[0, 1]` (§ *Where the advantage comes from*).
-/
