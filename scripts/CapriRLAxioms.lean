import Transformer

/-! Audit the Lean statements of the Field Notes note *Capri-RL: a push on the logits that does not fade*. -/

#print axioms Transformer.CapriRL.lambdaReturn_zero
#print axioms Transformer.CapriRL.lambdaReturn_succ
#print axioms Transformer.CapriRL.moveLogit_apply
#print axioms Transformer.CapriRL.moveLogit_zero
#print axioms Transformer.CapriRL.partitionFunction_pos
#print axioms Transformer.CapriRL.softmax_pos
#print axioms Transformer.CapriRL.sum_softmax
#print axioms Transformer.CapriRL.logSoftmax_eq_log_softmax
#print axioms Transformer.CapriRL.centeredScore_eq
#print axioms Transformer.CapriRL.centeredScore_moveLogit
#print axioms Transformer.CapriRL.hasDerivAt_centeredScore
#print axioms Transformer.CapriRL.hasDerivAt_moveLogit
#print axioms Transformer.CapriRL.hasDerivAt_logSoftmax
#print axioms Transformer.CapriRL.deriv_centeredScore_eq_deriv_logSoftmax
#print axioms Transformer.CapriRL.othersPartition_nonneg
#print axioms Transformer.CapriRL.partitionFunction_eq_add_others
#print axioms Transformer.CapriRL.partitionFunction_moveLogit
#print axioms Transformer.CapriRL.one_sub_softmax_moveLogit
#print axioms Transformer.CapriRL.one_sub_softmax_moveLogit_le
#print axioms Transformer.CapriRL.deriv_centeredScore_self
#print axioms Transformer.CapriRL.hasDerivAt_softmax
#print axioms Transformer.CapriRL.hasDerivAt_expectedReturn
#print axioms Transformer.CapriRL.sum_mul_centeredGradient
#print axioms Transformer.CapriRL.expected_push_baseline
#print axioms Transformer.CapriRL.sum_sampler_mul_centeredGradient
#print axioms Transformer.CapriRL.expected_push_sampler
#print axioms Transformer.CapriRL.klDivergence_self
#print axioms Transformer.CapriRL.sub_le_mul_log_div
#print axioms Transformer.CapriRL.sub_lt_mul_log_div
#print axioms Transformer.CapriRL.klDivergence_nonneg
#print axioms Transformer.CapriRL.klDivergence_eq_zero_iff
#print axioms Transformer.CapriRL.expected_push_baseline_of_klDivergence_eq_zero
#print axioms Transformer.CapriRL.eq_of_forall_baseline_unbiased
#print axioms Transformer.CapriRL.expected_push_constant_return
#print axioms Transformer.CapriRL.centeredScore_eq_sub_mul_log
#print axioms Transformer.CapriRL.hasDerivAt_centeredScore_of_mass
#print axioms Transformer.CapriRL.lambdaReturn_eq_sum
#print axioms Transformer.CapriRL.sum_lambda_weights
#print axioms Transformer.CapriRL.lambdaReturn_one
#print axioms Transformer.CapriRL.lambdaReturn_zero_succ
#print axioms Transformer.CapriRL.lambdaReturn_mem_Icc
#print axioms Transformer.CapriRL.lambdaReturn_sub_eq_sum
#print axioms Transformer.CapriRL.advantage_mem_Icc
#print axioms Transformer.CapriRL.valueTarget_mem_Icc
