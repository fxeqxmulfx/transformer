/// <reference types="vite/client" />

export const reportedSeeds = [11, 17, 23] as const;
export const heldOutCount = 4656;

interface MaskResult {
  readonly firstPerfect: number | undefined;
  readonly peakCorrect: number;
  readonly cap: number;
  readonly nonfiniteAt: number | undefined;
  readonly source: "Original sweep" | "Replay" | "Expanded sweep";
}

const records = import.meta.glob<string>([
  "../../runs/capri-projected-norms-1024-d256-h64-s11-cap10000/{protocol.txt,summary.csv}",
  "../../runs/projected-norms-74/d*-s*/{protocol.txt,summary.csv}",
  "../../runs/capri-projected-joint-input-grid-s*-cap*/d*-*/{protocol.txt,summary.csv}",
], { eager: true, import: "default", query: "?raw" });

function numberFrom(value: string | undefined) {
  return value && /^\d+$/.test(value) ? Number(value) : undefined;
}

function resultKey(depth: number, width: number, seed: number, mask: number) {
  return `${depth}/${width}/${seed}/${mask}`;
}

function collectResults() {
  const results = new Map<string, MaskResult>();
  for (const [path, text] of Object.entries(records)) {
    if (!path.endsWith("/summary.csv")) continue;
    const protocol = records[path.replace(/summary\.csv$/, "protocol.txt")];
    if (!protocol) continue;
    const fields = new Map(protocol.trim().split(/\r?\n/).slice(1).map((line) => {
      const [name, value] = line.split("=", 2);
      return [name, value];
    }));
    const depth = numberFrom(fields.get("depth"));
    const width = numberFrom(fields.get("ffn_width"));
    const seed = numberFrom(fields.get("seed"));
    const cap = numberFrom(fields.get("cap"));
    if (!depth || !width || !seed || !cap) continue;

    const source = path.includes("joint-input-grid") ? "Expanded sweep"
      : path.includes("projected-norms-74") ? "Replay" : "Original sweep";
    const [header, ...rows] = text.trim().split(/\r?\n/);
    const columns = header.split(",");
    const maskColumn = columns.indexOf("mask");
    const peakColumn = columns.indexOf("best_correct");
    const perfectColumn = columns.indexOf("first100");
    const nonfiniteColumn = columns.indexOf("nonfinite_at");
    for (const row of rows) {
      const cells = row.split(",");
      const mask = numberFrom(cells[maskColumn]);
      const peakCorrect = numberFrom(cells[peakColumn]);
      if (mask === undefined || peakCorrect === undefined) continue;
      const key = resultKey(depth, width, seed, mask);
      const previous = results.get(key);
      if (previous && (source !== "Expanded sweep" || (previous.source === source && previous.cap >= cap))) continue;
      results.set(key, {
        firstPerfect: numberFrom(cells[perfectColumn]),
        peakCorrect,
        cap,
        nonfiniteAt: numberFrom(cells[nonfiniteColumn]),
        source,
      });
    }
  }
  return results;
}

const results = collectResults();

export function maskResult(depth: number, width: number, seed: number, mask: number) {
  return results.get(resultKey(depth, width, seed, mask));
}
