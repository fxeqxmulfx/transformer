// How one SD19 training batch is prepared (capri_centi_image_recognize/main.cpp: the training
// loop's plan, host_batch and HostBatch::upload; model.cpp: AxisWindows).

export const trainingDigits = 275_446;
export const batchSize = 256;
export const updatesPerEpoch = Math.ceil(trainingDigits / batchSize);
export const lastBatch = trainingDigits - (updatesPerEpoch - 1) * batchSize;

/** Window starts on one axis: window i starts at floor(i(L − O)/n) and ends one overlap past the next start. */
export function axisWindows(length: number, count: number, overlap: number) {
  const start = (i: number) => Math.floor((i * (length - overlap)) / count);
  return Array.from({ length: count }, (_, i) => {
    const stop = i + 1 === count ? length : start(i + 1) + overlap;
    return { start: start(i), width: stop - start(i) };
  });
}

/** The default SD19 grid: 128 pixels, at most 8 per window, a one-pixel overlap. */
export const digitWindows = axisWindows(128, 19, 1);
export const slotsPerWindow = 64;
export const windowsPerDigit = digitWindows.length ** 2;

/** Pixel slots and Pad slots that one digit's 361 windows carry. */
export function slotCounts() {
  const covered = digitWindows.reduce((sum, window) => sum + window.width, 0) ** 2;
  const total = windowsPerDigit * slotsPerWindow;
  return { covered, pad: total - covered, total };
}

/**
 * Four toy digits on a 4 × 4 grid of windows. "." is blank paper; any other letter is a window
 * with ink. Inked windows are all different, as they almost always are in real scans.
 */
export const toyDigits: readonly { readonly label: string; readonly rows: readonly string[] }[] = [
  { label: "1", rows: ["..a.", ".bc.", "..d.", "..e."] },
  { label: "7", rows: ["fghi", "..j.", ".k..", ".l.."] },
  { label: "0", rows: [".mn.", "o..p", "q..r", ".st."] },
  { label: "4", rows: ["u.v.", "wxyz", "..A.", "..B."] },
];

/** Windows and distinct rows of the toy batch: every blank window shares one row. */
export function toyDistinct() {
  const windows = toyDigits.flatMap((digit) => digit.rows.flatMap((row) => [...row]));
  return { windows: windows.length, distinct: new Set(windows).size, inked: windows.filter((w) => w !== ".").length };
}

export type BatchFrame =
  | "list"
  | "last-slice"
  | "windows"
  | "slots"
  | "distinct"
  | "orders"
  | "pipeline-1"
  | "pipeline-2"
  | "pipeline-3";

export const batchFrames: readonly BatchFrame[] = [
  "list",
  "last-slice",
  "windows",
  "slots",
  "distinct",
  "orders",
  "pipeline-1",
  "pipeline-2",
  "pipeline-3",
];

/** The CPU and GPU lanes of the pipeline at time t: what each one works on. */
export function pipelineLanes(t: number): { readonly cpu: string; readonly gpu: string } {
  return { cpu: "build batch " + t, gpu: t === 1 ? "waits for batch 1" : "trains on batch " + (t - 1) };
}
