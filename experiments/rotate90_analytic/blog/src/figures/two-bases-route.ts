import { runs } from "../two-bases-runs.ts";
import { bars } from "./two-bases-spectra.ts";
import { twoBasesText } from "./two-bases-text.ts";

/** The seeds Figure 2 offers. */
export const routeSeeds = runs.seeds.map((run) => run.seed);

/** The entries of a list of 48 shares, frequency 1 first, as labels with their shares, largest first. */
function ranked(shares: readonly number[], symbol: string) {
  return shares.map((share, i) => ({ label: `${symbol}${i + 1}`, share })).sort((p, q) => q.share - p.share);
}

/** Figure 2: how the quotient reaches seed `seed`'s scores, by character and by wave. */
export function routeView(seed: number) {
  const text = twoBasesText.en;
  const run = runs.seeds.find((r) => r.seed === seed) ?? runs.seeds[0];
  const { characters, waves } = run.final.through;
  const top = Math.ceil(Math.max(...characters, ...waves, 0.05) * 20) / 20;
  const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
  const best = [...ranked(characters, "χ"), ...ranked(waves, "ψ")]
    .sort((p, q) => q.share - p.share)
    .slice(0, 4)
    .map(({ label, share }) => `${label} (${text.percent(share, 0)})`);
  return {
    seed: run.seed,
    top,
    characters: bars(characters, top, null, 1),
    waves: bars(waves, top, null, 1),
    readout: text.route.readout(run.seed, text.percent(sum(characters), 0), text.percent(sum(waves), 0), best.join(", ")),
  };
}
