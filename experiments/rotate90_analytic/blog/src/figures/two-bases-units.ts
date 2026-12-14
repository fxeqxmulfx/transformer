import { median, randomBestEither } from "../two-bases-facts.ts";
import { runs } from "../two-bases-runs.ts";
import { twoBasesText } from "./two-bases-text.ts";

/** Figure 3: the units of seed `seed`'s last feed-forward layer, one dot each. */
export function unitsView(seed: number) {
  const text = twoBasesText.en;
  const run = runs.seeds.find((r) => r.seed === seed) ?? runs.seeds[0];
  const { columns, units, additive } = run.rest.units;
  const column = (unit: readonly number[], name: string) => unit[columns.indexOf(name)];
  const dots = units.map((unit, i) => {
    const [xc, xw, cc, cw] = ["xCharacter", "xWave", "cCharacter", "cWave"].map((name) => column(unit, name));
    const across = Math.max(cc, cw);
    const up = Math.max(xc, xw);
    return {
      cx: 8 + 88 * across,
      cy: 92 - 88 * up,
      r: 0.4 + 6 * Math.sqrt(Math.max(0, column(unit, "rest"))),
      character: xc >= xw,
      title: `Unit ${i + 1}: x ${(100 * up).toFixed(0)}% in one ${xc >= xw ? "character" : "wave"}, c ${(100 * across).toFixed(0)}%, ${(100 * column(unit, "rest")).toFixed(1)}% of the rest`,
    };
  });
  const xBest = median(units.map((unit) => Math.max(column(unit, "xCharacter"), column(unit, "xWave"))));
  const characters = dots.filter((dot) => dot.character).length;
  const cBest = median(units.map((unit) => Math.max(column(unit, "cCharacter"), column(unit, "cWave"))));
  return {
    seed: run.seed,
    dots,
    /** Where a random function of one remainder falls on average: its best wave or character holds 10.5%. */
    random: { x: 8 + 88 * randomBestEither, y: 92 - 88 * randomBestEither },
    readout: text.units.readout(run.seed, text.percent(additive, 0), text.percent(xBest, 0), characters * 2 >= dots.length ? "character" : "wave", text.percent(cBest, 0)),
  };
}
