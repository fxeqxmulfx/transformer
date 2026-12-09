// FP32, TF32 and BF16 around Capri-Centi (capri_centi_image_recognize/two_pass_main.cpp sets
// LibTorch's float32 matmul precision to "high"): weights, AdamW moments, attention, softmax and
// normalization in FP32; the operands of every LibTorch matrix product rounded to TF32 in both
// passes, products accumulated in FP32. BF16 is shown for comparison; the model does not use it. Rounding is emulated here, to nearest with ties to even.

import { rate } from "./adamw-steps.ts";
import { normals } from "./init-draws.ts";

export type Format = "fp32" | "tf32" | "bf16";
export const formats: readonly Format[] = ["fp32", "tf32", "bf16"];
export const formatName: Record<Format, string> = { fp32: "FP32", tf32: "TF32", bf16: "BF16" };
/** Stored mantissa bits; every format has one sign bit and eight exponent bits. */
export const mantissaBits: Record<Format, number> = { fp32: 23, tf32: 10, bf16: 7 };

const word = new DataView(new ArrayBuffer(4));

/** The FP32 nearest to x, then rounded to the format's mantissa. */
export function roundTo(format: Format, x: number): number {
  word.setFloat32(0, x);
  const drop = 23 - mantissaBits[format];
  if (drop === 0) return word.getFloat32(0);
  const bits = word.getUint32(0);
  const unit = 2 ** drop;
  const rest = bits % unit;
  let kept = bits - rest;
  if (rest > unit / 2 || (rest === unit / 2 && (kept / unit) % 2 === 1)) kept += unit;
  word.setUint32(0, kept);
  return word.getFloat32(0);
}

export interface Fields {
  readonly sign: string;
  readonly exponent: string;
  /** All 23 FP32 mantissa bits of the rounded value; a format uses the leading ones. */
  readonly mantissa: string;
}

export function fields(format: Format, x: number): Fields {
  word.setFloat32(0, roundTo(format, x));
  const bits = word.getUint32(0).toString(2).padStart(32, "0");
  return { sign: bits[0], exponent: bits.slice(1, 9), mantissa: bits.slice(9) };
}

/** The gap from x to the next larger number of the format, for positive normal x. */
export function gapAbove(format: Format, x: number): number {
  const exponent = Math.floor(Math.log2(Math.abs(roundTo(format, x))));
  return 2 ** (exponent - mantissaBits[format]);
}

export const sample = 0.1;

/** RMS error of a 64-wide row times a 64 × 64 matrix, relative to the RMS of the exact product. */
export function productError(format: Format, size = 64): number {
  const draws = normals(size + size * size, 11);
  const raw = draws.slice(0, size).map((value) => Math.fround(value));
  const rms = Math.sqrt(raw.reduce((sum, value) => sum + value * value, 0) / size);
  const x = raw.map((value) => Math.fround(value / rms));
  const w = draws.slice(size).map((value) => Math.fround(value / 8));
  let error = 0, signal = 0;
  for (let j = 0; j < size; ++j) {
    let exact = 0, approx = 0;
    for (let i = 0; i < size; ++i) {
      const a = x[i], b = w[i * size + j];
      exact += a * b;
      const product = format === "fp32" ? Math.fround(a * b) : roundTo(format, a) * roundTo(format, b);
      approx = Math.fround(approx + Math.fround(product));
    }
    error += (approx - exact) ** 2;
    signal += exact ** 2;
  }
  return Math.sqrt(error / signal);
}

/** The rate of two-pass-w64-both at a peak-rate update and late in its cooldown. */
export const peakUpdate = { step: 800, rate: rate(0.003, 1650, 800) };
export const lateUpdate = { step: 1640, rate: rate(0.003, 1650, 1640) };

/** A weight of 0.1 stored in a format, after one step of a full learning rate downward. */
export function storedStep(format: Format, step: number) {
  const before = roundTo(format, sample);
  const after = roundTo(format, before - step);
  return { before, after, kept: before - after };
}

export type PrecisionFrame = "fp32" | "tf32" | "bf16" | "product" | "peak-update" | "late-update" | "where";
export const precisionFrames: readonly PrecisionFrame[] = ["fp32", "tf32", "bf16", "product", "peak-update", "late-update", "where"];
