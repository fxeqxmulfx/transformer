import { describe, expect, it, vi } from "vitest";
import { articlesFor, initialState, routeFromHash, routeToHash, transition } from "./core.ts";
import { capriNormMask, embeddingNormBits, noResidualGain, preReluNorm } from "./mask-settings.ts";
import { createStore } from "./store.ts";

const normalizationId = "normalization-order-and-residual-scaling-matter";
const normalization = "#/notes/" + normalizationId;
const embeddingId = "capri-norm-embedding-scale";
const embedding = "#/notes/" + embeddingId;
const attentionNormId = "capri-milli-attention-normalization-order";
const attentionNorm = "#/notes/" + attentionNormId;
const milliId = "capri-milli-attention-ablations";
const milli = "#/notes/" + milliId;
const siluId = "capri-milli-relu-to-silu";
const silu = "#/notes/" + siluId;
const division = "#/notes/modular-division-mod-97";
const fourBitId = "capri-four-bit-training";
const explainedId = "capri-centi-explained";
const normAfterSiluId = "capri-centi-norm-after-silu";
const milliV2Id = "capri-milli-v2";
const dirichletId = "capri-micro-dirichlet-clocks";
const twoBasesId = "capri-milli-two-bases";
const milliV3Id = "capri-milli-v3";
const loopDivisionIdentifier = "capri-milli-v7";
const selectiveCenteringIdentifier = "capri-rl-v2";
const capriRLId = "capri-rl";
const readScaleId = "normalize-on-write-scale-on-read";

describe("navigation", () => {
  it("resolves the previous Capri NVFP4 URL to the renamed article", () => {
    expect(routeToHash(routeFromHash("#/notes/capri-nvfp4"))).toBe("#/notes/" + fourBitId);
  });

  it.each(["#/", "#/topic/experiments", "#/topic/methods", "#/notes/" + fourBitId, attentionNorm, silu, milli, normalization, embedding, division, "#/notes/" + dirichletId, "#/notes/" + selectiveCenteringIdentifier])(
    "round-trips %s",
    (hash) => expect(routeToHash(routeFromHash(hash))).toBe(hash),
  );

  it.each(["", "#/notes/unknown", "#/topic/unknown"])(
    "opens the journal for %j",
    (hash) => expect(routeFromHash(hash)).toEqual({ page: "journal", filter: "all" }),
  );

  it("filters the catalog by topic", () => {
    const journal = articlesFor("all").map((article) => article.id);
    expect(journal).toEqual([loopDivisionIdentifier, selectiveCenteringIdentifier, readScaleId, capriRLId, milliV3Id, twoBasesId, dirichletId, milliV2Id, normAfterSiluId, explainedId, fourBitId, milliId, siluId, attentionNormId, embeddingId, normalizationId, "modular-division-mod-97"]);
    expect(articlesFor("experiments").map((article) => article.id)).toEqual([loopDivisionIdentifier, milliV3Id, twoBasesId, dirichletId, milliId, siluId, attentionNormId, normalizationId]);
    expect(articlesFor("methods").map((article) => article.id)).toEqual([selectiveCenteringIdentifier, readScaleId, capriRLId, milliV2Id, normAfterSiluId, explainedId, fourBitId, embeddingId, "modular-division-mod-97"]);
  });

  it("keeps interactions on a repeated route and resets them on a new route", () => {
    const initial = initialState(normalization);
    const edited = transition(initial, { type: "set-mask-depth", depth: 32 });
    expect(transition(edited, { type: "location-changed", hash: normalization })).toBe(edited);
    const journal = transition(edited, { type: "show-journal", filter: "experiments" });
    expect(journal.route).toEqual({ page: "journal", filter: "experiments" });
    expect(transition(journal, { type: "location-changed", hash: normalization })).toEqual(initial);
  });
});

describe("normalization graph", () => {
  it("starts at Capri-Norm, toggles a site, and resets the mask at the chosen depth", () => {
    const initial = initialState(normalization);
    expect(initial.maskGrid).toEqual({ bits: 675, depth: 64 });
    const toggled = transition(initial, { type: "toggle-mask-bit", bits: preReluNorm });
    expect(toggled.maskGrid.bits).toBe(691);
    const deeper = transition(toggled, { type: "set-mask-depth", depth: 128 });
    expect(transition(deeper, { type: "reset-mask" }).maskGrid).toEqual({ bits: capriNormMask, depth: 128 });
    expect(initial.maskGrid).toEqual({ bits: 675, depth: 64 });
  });

  it("applies a layout with the current embedding and residual scaling bits", () => {
    const initial = initialState(normalization);
    const periWithFinal = { type: "select-mask-layout", layout: 580 } as const;
    expect(transition(initial, periWithFinal).maskGrid.bits).toBe(711);
    const raw = transition(initial, { type: "toggle-mask-bit", bits: embeddingNormBits });
    const unitGain = transition(raw, { type: "toggle-mask-bit", bits: noResidualGain });
    expect(transition(unitGain, periWithFinal).maskGrid.bits).toBe(16964);
  });
});

describe("article figures", () => {
  it("starts with the optional sites off and lets every switch change the mask", () => {
    const initial = initialState(attentionNorm);
    expect(initial.divisionAttention).toEqual({ depth: 64, mask: 0 });
    for (const bit of [2, 4, 32, 64, 128, 256, 1536, 1537, 16384] as const) {
      const toggled = transition(initial, { type: "toggle-division-attention-bit", bit });
      expect(toggled.divisionAttention.mask).toBe(bit);
    }
    const after = transition(initial, { type: "set-division-attention-mode", site: "scores", choice: 2048 });
    expect(after.divisionAttention.mask).toBe(2048);
    expect(after.attentionNormDepth).toBe("all");
    const journal = transition(after, { type: "show-journal" });
    expect(transition(journal, { type: "location-changed", hash: attentionNorm }).divisionAttention).toEqual(initial.divisionAttention);
  });

  it("chooses exclusive projected Q/K and score modes and keeps input switches independent", () => {
    const initial = initialState(attentionNorm);
    const valueInput = transition(initial, { type: "toggle-division-attention-bit", bit: 1537 });
    expect(valueInput.divisionAttention.mask & 1537).toBe(1537);
    const queryInput = transition(valueInput, { type: "toggle-division-attention-bit", bit: 1536 });
    expect(queryInput.divisionAttention.mask & 1537).toBe(1);
    const separated = transition(queryInput, { type: "set-division-attention-mode", site: "projected-qk", choice: 24 });
    expect(separated.divisionAttention.mask & (24 | 4096)).toBe(24);
    const after = transition(separated, { type: "set-division-attention-mode", site: "scores", choice: 2048 });
    expect(after.divisionAttention.mask & (2048 | 8192)).toBe(2048);
    const both = transition(after, { type: "set-division-attention-mode", site: "scores", choice: 32768 });
    expect(both.divisionAttention.mask & (2048 | 8192 | 32768)).toBe(32768);
    const raw = transition(both, { type: "set-division-attention-mode", site: "scores", choice: 0 });
    expect(raw.divisionAttention.mask & (2048 | 8192 | 32768)).toBe(0);
    expect(raw.divisionAttention.mask & (24 | 4096)).toBe(24);
  });

  it("changes the attention norm depth and resets it on a new visit", () => {
    const initial = initialState(attentionNorm);
    expect(initial.attentionNormDepth).toBe("all");
    const filtered = transition(initial, { type: "set-attention-norm-depth", depth: 64 });
    expect(filtered.attentionNormDepth).toBe(64);
    expect(filtered.maskGrid).toBe(initial.maskGrid);
    const journal = transition(filtered, { type: "show-journal" });
    expect(transition(journal, { type: "location-changed", hash: attentionNorm })).toEqual(initial);
  });

  it("changes either operand or selects both in one division message", () => {
    const initial = initialState(division);
    expect(initial.division).toEqual({ numerator: 1, denominator: 2 });
    const newDenominator = transition(initial, { type: "set-division", operands: { denominator: 3 } });
    expect(newDenominator.division).toEqual({ numerator: 1, denominator: 3 });
    const selected = transition(newDenominator, { type: "set-division", operands: { numerator: 4, denominator: 5 } });
    expect(selected.division).toEqual({ numerator: 4, denominator: 5 });
    expect(selected.maskGrid).toBe(initial.maskGrid);
  });

  it("selects a trace column independently of the opening table", () => {
    const initial = initialState(division);
    expect(initial.divisionTraceColumn).toBe(2);
    const selected = transition(initial, { type: "set-division-trace-column", column: 96 });
    expect(selected.divisionTraceColumn).toBe(96);
    expect(selected.division).toBe(initial.division);
  });

  it("runs the division proof on demand and leaves the table selection intact", () => {
    const initial = initialState(division);
    const checked = transition(initial, { type: "run-division-proof" });
    expect(initial.divisionProofResult).toBeNull();
    expect(checked.divisionProofResult).toBe("Each of the 9,312 operand pairs has exactly one solution.");
    expect(checked.division).toBe(initial.division);
  });

  it("keeps each comparison's value and depth independent of the other figures", () => {
    const initial = initialState(normalization);
    const dragged = transition(initial, { type: "set-comparison-value", kind: "afterRelu", value: 0.003 });
    const shallower = transition(dragged, { type: "set-comparison-depth", kind: "scale", depth: 32 });
    expect(shallower.comparisonValues).toEqual({ ...initial.comparisonValues, afterRelu: 0.003 });
    expect(shallower.comparisonDepths).toEqual({ scale: 32, beforeScale: 128 });
    expect(shallower.maskGrid).toBe(initial.maskGrid);
    expect(shallower.route).toBe(initial.route);
    expect(initial.comparisonValues.afterRelu).toBe(0.01);
  });
});

describe("Zustand store", () => {
  it("publishes one snapshot per transition and stops notifying an unsubscribed listener", () => {
    const initial = initialState(normalization);
    const store = createStore(initial);
    const listener = vi.fn();
    const unsubscribe = store.subscribe(listener);

    store.send({ type: "location-changed", hash: normalization });
    expect(listener).not.toHaveBeenCalled();
    store.send({ type: "set-division", operands: { numerator: 3, denominator: 4 } });
    expect(listener).toHaveBeenCalledExactlyOnceWith(store.getState(), initial);
    expect(store.getState().division).toEqual({ numerator: 3, denominator: 4 });

    unsubscribe();
    store.send({ type: "set-mask-depth", depth: 128 });
    expect(listener).toHaveBeenCalledTimes(1);
    expect(store.getState().maskGrid.depth).toBe(128);
    expect(store.getInitialState()).toBe(initial);
  });
});

describe("animated figures", () => {
  const start = initialState("#/notes/" + dirichletId);

  it("start finished, so the static page shows the whole picture", () => {
    expect(start.motions.roots).toEqual({ frame: 96, target: 96 });
    expect(start.dirichlet.rootsFrequency).toBe(1);
  });

  it("restart from the beginning when played at the end, and advance at their speed", () => {
    const playing = transition(start, { type: "play-motion", id: "roots" });
    expect(playing.motions.roots).toEqual({ frame: 0, target: 96 });
    const later = transition(playing, { type: "advance-motions", seconds: 0.5 });
    expect(later.motions.roots).toEqual({ frame: 8, target: 96 });
    const done = transition(later, { type: "advance-motions", seconds: 60 });
    expect(done.motions.roots).toEqual({ frame: 96, target: 96 });
    expect(transition(done, { type: "advance-motions", seconds: 1 })).toBe(done);
  });

  it("never step backward, whatever time a display frame reports", () => {
    // A display frame's timestamp is when the frame began, which can come before the moment the
    // animation was woken: the first step of a playback could then be negative, and frame 0 fell
    // to -0.5, which no figure can draw.
    const playing = transition(start, { type: "play-motion", id: "roots" });
    expect(transition(playing, { type: "advance-motions", seconds: -0.03 })).toBe(playing);
    const halfway = transition(transition(start, { type: "set-walk-order", byLog: true }), { type: "advance-motions", seconds: 0.5 });
    const reversing = transition(halfway, { type: "set-walk-order", byLog: false });
    expect(reversing.motions.order.frame).toBeGreaterThan(0);
    expect(reversing.motions.order.target).toBe(0);
    expect(transition(reversing, { type: "advance-motions", seconds: -1 })).toBe(reversing);
    expect(transition(playing, { type: "advance-motions", seconds: Number.NaN })).toBe(playing);
  });

  it("pause where they are, seek within their span, and finish at once for reduced motion", () => {
    const playing = transition(transition(start, { type: "seek-motion", id: "roots", frame: 10 }), { type: "play-motion", id: "roots" });
    expect(playing.motions.roots).toEqual({ frame: 10, target: 96 });
    const paused = transition(transition(playing, { type: "advance-motions", seconds: 0.25 }), { type: "pause-motion", id: "roots" });
    expect(paused.motions.roots).toEqual({ frame: 14, target: 14 });
    expect(transition(paused, { type: "seek-motion", id: "roots", frame: 500 }).motions.roots).toEqual({ frame: 96, target: 96 });
    expect(transition(playing, { type: "advance-motions", seconds: Infinity }).motions.roots).toEqual({ frame: 96, target: 96 });
  });

  it("reorder the walk by logarithm and back, from wherever the reordering is", () => {
    expect(start.motions.walk).toEqual({ frame: 96, target: 96 });
    expect(start.motions.order).toEqual({ frame: 0, target: 0 });
    const byLog = transition(start, { type: "set-walk-order", byLog: true });
    expect(byLog.motions.order).toEqual({ frame: 0, target: 1 });
    const halfway = transition(byLog, { type: "advance-motions", seconds: 0.5 });
    expect(halfway.motions.order.frame).toBeCloseTo(0.3, 12);
    const back = transition(halfway, { type: "set-walk-order", byLog: false });
    expect(back.motions.order).toEqual({ frame: halfway.motions.order.frame, target: 0 });
  });

  it("change one of a, b and k in Figure 3 at a time, starting from the hidden cell (68, 52)", () => {
    expect(start.dirichlet.characters).toEqual({ a: 68, b: 52, k: 1 });
    const chosen = transition(transition(start, { type: "set-character", choice: { k: 12 } }), { type: "set-character", choice: { b: 5 } });
    expect(chosen.dirichlet.characters).toEqual({ a: 68, b: 5, k: 12 });
  });

  it("toggle the clock's frequencies and keep them sorted", () => {
    expect(start.dirichlet.clock).toEqual([1]);
    const more = transition(transition(start, { type: "toggle-clock-frequency", k: 12 }), { type: "toggle-clock-frequency", k: 7 });
    expect(more.dirichlet.clock).toEqual([1, 7, 12]);
    expect(transition(more, { type: "toggle-clock-frequency", k: 1 }).dirichlet.clock).toEqual([7, 12]);
    expect(transition(more, { type: "set-clock-frequencies", frequencies: [48, 7, 7] }).dirichlet.clock).toEqual([7, 48]);
  });

  it("switch Figure 4 to the trained clock and back to equal weights on any frequency change", () => {
    const trained = transition(start, { type: "show-trained-clock" });
    expect(trained.dirichlet.clockTrained).toBe(true);
    expect(transition(trained, { type: "toggle-clock-frequency", k: 7 }).dirichlet).toMatchObject({ clock: [1, 7], clockTrained: false });
    expect(transition(trained, { type: "set-clock-frequencies", frequencies: [] }).dirichlet.clockTrained).toBe(false);
  });

  it("step Figure 5 through its four saved epochs and keep the chosen unit", () => {
    expect(start.motions.training).toEqual({ frame: 3, target: 3 });
    const replay = transition(transition(start, { type: "set-traced-unit", index: 2 }), { type: "play-motion", id: "training" });
    expect(replay.dirichlet.unit).toBe(2);
    expect(transition(replay, { type: "advance-motions", seconds: 2.5 }).motions.training.frame).toBe(2);
  });

  it("reorder Figure 6 by logarithm and change its cell one coordinate at a time", () => {
    expect(start.motions.table).toEqual({ frame: 0, target: 0 });
    expect(start.dirichlet.cell).toEqual({ a: 68, b: 52 });
    const byLog = transition(start, { type: "set-table-order", byLog: true });
    expect(byLog.motions.table).toEqual({ frame: 0, target: 1 });
    expect(transition(byLog, { type: "advance-motions", seconds: 1 }).motions.table.frame).toBeCloseTo(0.5, 12);
    expect(transition(start, { type: "set-table-cell", cell: { b: 5 } }).dirichlet.cell).toEqual({ a: 68, b: 5 });
  });

  it("bring a chosen seed forward in Figure 8, seed 23 first", () => {
    expect(start.dirichlet.lossSeed).toBe(23);
    expect(transition(start, { type: "set-loss-seed", seed: 53 }).dirichlet.lossSeed).toBe(53);
  });

  it("keep the chosen frequency until the reader leaves the page", () => {
    const chosen = transition(start, { type: "set-roots-frequency", k: 32 });
    expect(chosen.dirichlet.rootsFrequency).toBe(32);
    expect(transition(chosen, { type: "show-journal" }).dirichlet.rootsFrequency).toBe(1);
  });
});
