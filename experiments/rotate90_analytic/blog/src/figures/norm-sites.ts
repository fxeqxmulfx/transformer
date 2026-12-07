// Where Capri-Centi divides a row by its RMS (capri_centi_image_recognize/model.cpp: embedding,
// rotated_qkv, attention_reference, block_tail; prefix_tiles.cpp: window summaries). Mask 675
// (Capri-Norm) sets the table and feed-forward sites, mask 12290 the attention sites. The toy rows
// are made-up numbers, eight wide instead of 64.

export const capriNorm = 675;
export const attentionMask = 12290;

/** RMSNorm without its ε, which is 10⁻⁵ in Capri-Centi and invisible at these sizes. */
export function rmsOf(row: readonly number[]): number {
  return Math.sqrt(row.reduce((sum, value) => sum + value * value, 0) / row.length);
}

export function normalized(row: readonly number[]): number[] {
  const rms = rmsOf(row);
  return row.map((value) => value / rms);
}

/** One divisor for a token's query and key in one head: the RMS of the two together. */
export function jointDivisor(q: readonly number[], k: readonly number[]): number {
  return rmsOf([...q, ...k]);
}

export interface NormSite {
  readonly id: string;
  readonly title: string;
  readonly formula: string;
  /** Which mask and bit decide this site, and whether the bit is on. */
  readonly switch: { readonly mask: number | "Centi"; readonly bits: string; readonly on: boolean };
  /** Toy rows before the site; the second is the key at the joint divisor. */
  readonly rows: readonly (readonly number[])[];
  readonly mode: "row" | "joint" | "raw";
}

export const normSites: readonly NormSite[] = [
  {
    id: "lookup",
    title: "Token lookup",
    formula: "x = E[t] / RMS(E[t])",
    switch: { mask: capriNorm, bits: "bits 1 and 2", on: true },
    rows: [[0.21, -0.08, 0.15, -0.19, 0.03, 0.12, -0.14, 0.06]],
    mode: "row",
  },
  {
    id: "qkv",
    title: "Q, K and V read the raw row",
    formula: "q, k, v = x W_Q, x W_K, x W_V",
    switch: { mask: attentionMask, bits: "bit 1", on: false },
    rows: [[1.3, -0.4, 0.2, 1.9, -0.7, 0.5, -1.2, 0.3]],
    mode: "raw",
  },
  {
    id: "joint",
    title: "One divisor for query and key",
    formula: "q, k ← q / D, k / D with D = RMS of q and k together",
    switch: { mask: attentionMask, bits: "bit 4096", on: true },
    rows: [
      [2.4, -0.8, 1.8, 0.6, -2.2, 1.2, 0.4, -1.6],
      [0.6, 0.2, -0.4, 0.8, 0.4, -0.2, 0.6, 0.2],
    ],
    mode: "joint",
  },
  {
    id: "scores",
    title: "The row of scores",
    formula: "z = r / RMS(r), then softmax(s · ln(n + e) · z)",
    switch: { mask: attentionMask, bits: "bit 8192", on: true },
    rows: [[5.1, 1.2, -0.7, 0.4, 2.3, -1.5]],
    mode: "row",
  },
  {
    id: "write",
    title: "The attention write",
    formula: "x ← x + γ · RMS(a W_O)",
    switch: { mask: attentionMask, bits: "bit 2", on: true },
    rows: [[0.5, -0.2, 0.9, 0.1, -0.6, 0.3, 0.2, -0.4]],
    mode: "row",
  },
  {
    id: "ffn-input",
    title: "Up reads the raw sum",
    formula: "y = x, as it is",
    switch: { mask: capriNorm, bits: "bits 4 and 8", on: false },
    rows: [[1.6, -0.9, 0.4, 2.2, -1.1, 0.8, -1.4, 0.5]],
    mode: "raw",
  },
  {
    id: "activation",
    title: "After SiLU",
    formula: "u = RMS(SiLU(y W_up))",
    switch: { mask: capriNorm, bits: "bit 32", on: true },
    rows: [[1.3, -0.2, 0.05, 2.1, -0.1, 0.7, 0, 1.6]],
    mode: "row",
  },
  {
    id: "down",
    title: "After Down",
    formula: "x ← y + γ · RMS(u W_down)",
    switch: { mask: capriNorm, bits: "bit 512", on: true },
    rows: [[0.3, -0.5, 0.1, 0.4, -0.2, 0.6, -0.3, 0.2]],
    mode: "row",
  },
  {
    id: "summary",
    title: "A window's summary",
    formula: "summary = RMS(last row of the window)",
    switch: { mask: "Centi", bits: "", on: true },
    rows: [[2.4, -1.1, 0.7, 3.0, -0.6, 1.5, -2.0, 0.9]],
    mode: "row",
  },
  {
    id: "readout",
    title: "Scoring the digits",
    formula: "logit_d = h · E[d] / RMS(E[d]), with h raw",
    switch: { mask: capriNorm, bits: "bit 64 off, bit 128 on", on: false },
    rows: [[3.0, -2.2, 1.4, 4.1, -1.3, 2.6, -2.9, 1.1]],
    mode: "raw",
  },
];

/** The rows after a site. */
export function afterSite(site: NormSite): number[][] {
  if (site.mode === "raw") return site.rows.map((row) => [...row]);
  if (site.mode === "row") return site.rows.map(normalized);
  const divisor = jointDivisor(site.rows[0], site.rows[1]);
  return site.rows.map((row) => row.map((value) => value / divisor));
}

/** The residual gain 1/√(2E) for E block evaluations: four blocks and one pass give E = 4. */
export function residualGain(blocks: number, passes = 1): number {
  const evaluations = blocks < 3 ? blocks : 2 + passes * (blocks - 2);
  return 1 / Math.sqrt(2 * evaluations);
}

/** The set bits of a mask, largest first. */
export function maskBits(mask: number): number[] {
  return Array.from({ length: 16 }, (_, i) => 2 ** (15 - i)).filter((bit) => mask & bit);
}
