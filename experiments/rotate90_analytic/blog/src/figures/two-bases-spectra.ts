import { basisFunction, inCharacters, inWaves } from "../two-bases-math.ts";
import type { BasisKind } from "../two-bases-math.ts";
import { subscript, twoBasesText } from "./two-bases-text.ts";

/** The bars of one panel: `shares[i]` at frequency `first + i`, scaled so the panel's top is `top`. */
export function bars(shares: readonly number[], top: number, chosen: number | null = null, first = 0) {
  const width = 100 / shares.length;
  return shares.map((share, i) => ({
    x: i * width + width * 0.15,
    width: width * 0.7,
    height: (40 * Math.min(share, top)) / top,
    chosen: i + first === chosen,
    title: `${i + first}: ${(100 * share).toFixed(2)}%`,
  }));
}

/** The panel's top: the largest share, rounded up to a round number of percent. */
function topOf(shares: readonly number[]) {
  const largest = Math.max(...shares);
  const steps = [0.02, 0.05, 0.1, 0.2, 0.5, 1];
  return steps.find((step) => largest <= step) ?? 1;
}

/** How a function's power spreads over one basis: one element, or `count` equal ones besides the trivial. */
function describe(shares: readonly number[], basis: "waves" | "characters", trivial: string) {
  const text = twoBasesText.en.spectra;
  const percent = (x: number) => twoBasesText.en.percent(x, 2);
  const held = shares.filter((s) => s > 1e-9);
  if (held.length === 1) return text.single(basis === "waves" ? text.oneWave : text.oneCharacter);
  const nontrivial = shares.slice(1).filter((s) => s > 1e-9);
  const rest = shares[0] > 1e-9 ? text.restTrivial(trivial, percent(shares[0])) : text.restZero(trivial);
  return text.spread(nontrivial.length, basis === "waves" ? text.waves : text.characters, percent(nontrivial[0]), rest);
}

/** Figure 1: the wave ψ_k or the character χ_k, written in the 97 waves and in the 96 characters. */
export function spectraView(kind: BasisKind, k: number) {
  const text = twoBasesText.en.spectra;
  const f = basisFunction(kind, k);
  const waves = inWaves(f);
  const characters = inCharacters(f);
  const name = text.name(kind, k);
  return {
    name,
    waves: { bars: bars(waves, topOf(waves), kind === "wave" ? k : null), top: topOf(waves) },
    characters: { bars: bars(characters, topOf(characters), kind === "character" ? k : null), top: topOf(characters) },
    readout: text.readout(name, describe(waves, "waves", `ψ${subscript(0)}`), describe(characters, "characters", `χ${subscript(0)}`)),
  };
}
