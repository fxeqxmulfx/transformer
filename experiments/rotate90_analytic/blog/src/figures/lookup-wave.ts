import { lookupRun } from "../capri-milli-v3-runs.ts";
import { clearedByPass } from "../capri-milli-v3-facts.ts";
import { knownLabel, passesText, percent, seedChoices, shade } from "./lookup-accuracy.ts";

const left = 25;
const top = 8;
const rowHeight = 4.6;

/** Figure 2: after each visit of a block, which tables' names the classifier already turns into the right letter. */
export function waveView(label: string, passes: number) {
  const run = lookupRun(knownLabel(label));
  const choices = run.test.map((test) => test.passes);
  const chosen = choices.includes(passes) ? passes : run.most;
  const trace = run.traces[String(chosen)].solved;
  const visits = trace.length - 1;
  const width = 76 / (visits + 1);
  const names = trace[0].map((_, column, { length }) =>
    column === length - 1 ? "the question" : column === 0 ? "last table" : column === length - 2 ? "first table" : `${column} before it`,
  );
  return {
    label: run.label,
    passes: chosen,
    models: seedChoices,
    choices,
    cell: { width, height: rowHeight },
    height: top + names.length * rowHeight + 2.5,
    columns: trace.map((_, visit) => ({ x: left + (visit + 0.5) * width, name: String(visit) })),
    rows: names.map((name, column) => ({
      name,
      y: top + column * rowHeight + (column === names.length - 1 ? 1.5 : 0),
      cells: trace.map((shares, visit) => ({
        x: left + visit * width,
        shade: shade(shares[column]),
        text: visits <= 10 ? percent(shares[column]) : "",
        title: `${name}, after ${visit} ${visit === 1 ? "visit" : "visits"}: ${(100 * shares[column]).toFixed(1)}%`,
      })),
    })),
    description: `Seed ${run.seed}, ${passesText(chosen)}: the share of names whose letter the classifier reads, by visits across and by tables down`,
    readout: `Seed ${run.seed}, ${passesText(chosen)}. Tables cleared after each pass, that is, read right at least 90% of the time with every later one: ${clearedByPass(run, chosen).join(", ")}. The question, ten lookups from the options: ${(100 * trace[visits][trace[visits].length - 1]).toFixed(1)}% right at the end.`,
  };
}
