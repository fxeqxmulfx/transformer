import { endRoad, pairsRoad, pairsSettings, runsOf, settingOf } from "../two-bases-facts.ts";
import { pairs } from "../two-bases-pairs.ts";
import type { PairsRun } from "../two-bases-pairs.ts";
import { twoBasesText } from "./two-bases-text.ts";

const x = (held: number) => 8 + 88 * held;
const y = (hidden: number) => 92 - 88 * hidden;

/** A run's path as SVG points, to a tenth of a unit, without repeated points. */
function points(run: PairsRun) {
  const out: string[] = [];
  for (const [, held, hidden] of run.log.path) {
    const point = `${x(held).toFixed(1)},${y(hidden).toFixed(1)}`;
    if (out[out.length - 1] !== point) out.push(point);
  }
  return out.join(" ");
}

/** Figure 4: every run of the hidden-pairs sweep as a path through training, with the runs of `setting` brought forward. */
export function pairsView(setting: string) {
  const text = twoBasesText.en.pairs;
  const chosen = pairsSettings.includes(setting) ? setting : pairsSettings[0];
  const paths = pairs.runs.map((run) => {
    const road = pairsRoad(run);
    const { held, pairs: hidden } = run.log.end;
    return {
      key: `${settingOf(run)}/${run.seed}`,
      points: points(run),
      end: { cx: x(held.accuracy), cy: y(hidden.accuracy) },
      road,
      chosen: settingOf(run) === chosen,
      title: text.title(text.name(run.rate, run.decay), run.seed, twoBasesText.en.percent(held.accuracy), twoBasesText.en.percent(hidden.accuracy), text.road[road], twoBasesText.en.percent(endRoad(run).clock, 0)),
    };
  });
  const these = runsOf(chosen);
  const count = (road: string) => these.filter((run) => pairsRoad(run) === road).length;
  const range = (values: readonly number[]) => {
    const [low, high] = [Math.min(...values), Math.max(...values)].map((v) => twoBasesText.en.percent(v));
    return low === high ? low : `${low} to ${high}`;
  };
  const settings = pairsSettings.map((s) => {
    const [rate, decay] = s.split("/").map(Number);
    return { value: s, label: text.setting(rate, decay) };
  });
  return {
    setting: chosen,
    settings,
    label: text.label(settings.find((s) => s.value === chosen)!.label),
    // The others first, so that the chosen runs are drawn on top.
    paths: [...paths.filter((p) => !p.chosen), ...paths.filter((p) => p.chosen)],
    readout: text.readout(
      text.name(these[0].rate, these[0].decay),
      these.length,
      count("waves"),
      count("characters"),
      count("none"),
      range(these.map((run) => run.log.end.held.accuracy)),
      range(these.map((run) => run.log.end.pairs.accuracy)),
    ),
  };
}
