// SSMax as Capri-Centi applies it (capri_centi_image_recognize/two_pass_model.cpp, Layout, and
// two_pass_attention.cu):
// after score RMSNorm, every score of query row n (zero-based, so n + 1 keys are visible) is
// multiplied by s · ln(n + e) before softmax. Nakanishi, arXiv:2501.19399, multiplies by s · log n
// for n keys.

/** The SSMax multiplier at zero-based row n with head gain s. */
export function multiplier(row: number, gain = 1): number {
  return gain * Math.log(row + Math.E);
}

/**
 * The softmax weight of one key whose normalized score exceeds the other keys' equal scores by
 * `gap`, among `keys` visible keys, after every score is multiplied by `scale`.
 */
export function standoutWeight(keys: number, gap: number, scale: number): number {
  return 1 / (1 + (keys - 1) * Math.exp(-gap * scale));
}

export function softmaxWeight(keys: number, gap: number): number {
  return standoutWeight(keys, gap, 1);
}

export function ssmaxWeight(keys: number, gap: number, gain = 1): number {
  return standoutWeight(keys, gap, multiplier(keys - 1, gain));
}

/** The most keys a row sees: the last pixel of the last tile's fork in drawing order, after the 259
 * stream rows before that tile. */
export const maxKeys = 340;
export const ssmaxGaps = [0.5, 1, 1.5, 2] as const;
export type SsmaxGap = (typeof ssmaxGaps)[number];
export const defaultGap: SsmaxGap = 1.5;

/** The key counts the cursor visits, one per frame. */
export const ssmaxFrames: readonly number[] = [1, 2, 3, 5, 10, 20, 50, 100, 200, maxKeys];

/** Log-spaced key counts for drawing both curves. */
export const curveKeys: readonly number[] = Array.from({ length: 81 }, (_, i) => Math.exp((i / 80) * Math.log(maxKeys)));

export function isGap(value: number): value is SsmaxGap {
  return (ssmaxGaps as readonly number[]).includes(value);
}
