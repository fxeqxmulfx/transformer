import type { State } from "../core.ts";

type Stage = readonly [name: string, detail?: string]

const attention: readonly Stage[] = [
  ["Project Q and K"],
  ["Joint Q/K RMSNorm", "One shared divisor per token and head"],
  ["1D LeRoPE", "Rotate Q and K with learned frequencies"],
  ["Raw causal dot products"],
  ["Score RMSNorm", "Across the visible keys · ε = 10⁻⁸"],
  ["SSMax", "Multiply by s × ln(n + e), then softmax · s = head gain, n = zero-based query row"],
]

const divisionHyperparameters = [
  ["Vocabulary", "97 tokens"],
  ["Context length", "2 tokens"],
  ["Residual and FFN widths d, H", "32, 32"],
  ["Attention heads × head width", "1 × 32"],
  ["LeRoPE bands per head", "16"],
  ["Stored blocks L", "32"],
  ["Middle-stack passes p", "1"],
  ["Additional replays", "0"],
  ["Block applications", "32"],
  ["Attention mask", "12290"],
  ["Residual gain γ", "1/8"],
] as const

const format = new Intl.NumberFormat("en")

const formatAccuracy = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 })

type DivisionGraphState = State["divisionAttention"]

export { type Stage, attention, divisionHyperparameters, format, formatAccuracy, type DivisionGraphState };
