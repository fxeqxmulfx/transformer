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

describe("navigation", () => {
  it("resolves the previous Capri NVFP4 URL to the renamed article", () => {
    expect(routeToHash(routeFromHash("#/notes/capri-nvfp4"))).toBe("#/notes/" + fourBitId);
  });

  it.each(["#/", "#/topic/experiments", "#/topic/methods", "#/notes/" + fourBitId, attentionNorm, silu, milli, normalization, embedding, division])(
    "round-trips %s",
    (hash) => expect(routeToHash(routeFromHash(hash))).toBe(hash),
  );

  it.each(["", "#/notes/unknown", "#/topic/unknown"])(
    "opens the journal for %j",
    (hash) => expect(routeFromHash(hash)).toEqual({ page: "journal", filter: "all" }),
  );

  it("filters the catalog by topic", () => {
    const journal = articlesFor("all").map((article) => article.id);
    expect(journal).toEqual([explainedId, fourBitId, milliId, siluId, attentionNormId, embeddingId, normalizationId, "modular-division-mod-97"]);
    expect(articlesFor("experiments").map((article) => article.id)).toEqual([milliId, siluId, attentionNormId, normalizationId]);
    expect(articlesFor("methods").map((article) => article.id)).toEqual([explainedId, fourBitId, embeddingId, "modular-division-mod-97"]);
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

describe("digit stream order", () => {
  it("starts in recognition order, switches order from step zero, and clamps to the chosen stream", () => {
    const start = initialState("#/notes/capri-centi-explained");
    expect(start.digitOrder).toEqual({ order: "recognize", step: 0 });
    const walked = transition(start, { type: "set-digit-step", step: 9 });
    expect(walked.digitOrder.step).toBe(6);
    const drawn = transition(walked, { type: "set-digit-order", order: "draw" });
    expect(drawn.digitOrder).toEqual({ order: "draw", step: 0 });
    expect(transition(drawn, { type: "set-digit-step", step: 9 }).digitOrder.step).toBe(6);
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

describe("digit recognition playback", () => {
  it("pauses on selection, ignores stale ticks, stops on the score and replays from the bitmap", () => {
    const store = createStore(initialState("#/notes/capri-centi-explained"));
    const toggle = () => store.send({ type: "toggle-digit-playback" });
    const tick = () => store.send({ type: "advance-digit-playback" });
    const trace = () => store.getState().digitTrace;
    toggle();
    tick();
    expect(trace()).toEqual({ step: 1, playing: true });
    store.send({ type: "select-digit-step", step: 3 });
    tick();
    expect(trace()).toEqual({ step: 3, playing: false });
    toggle();
    tick();
    tick();
    expect(trace()).toEqual({ step: 4, playing: false });
    toggle();
    expect(trace()).toEqual({ step: 0, playing: true });
    toggle();
    tick();
    expect(trace()).toEqual({ step: 0, playing: false });
  });
});

describe("illustrated reply playback", () => {
  it("keeps the two timelines independent and can pause, complete and replay a reply", () => {
    const store = createStore(initialState("#/notes/capri-centi-explained"));
    const image = () => store.getState().replyTraces.image;
    const mixed = () => store.getState().replyTraces.mixed;
    const initialImage = image();
    const control = (action: "toggle" | "tick" | "previous" | "next" | "tick-stage") =>
      store.send({ type: "control-reply", kind: "mixed", action });
    control("toggle");
    control("tick");
    expect(mixed().frame).toBe(1);
    control("toggle");
    control("tick");
    expect(mixed()).toEqual({ frame: 1, playing: false });
    control("next");
    expect(mixed().frame).toBe(47);
    control("previous");
    expect(mixed().frame).toBe(23);
    control("toggle");
    for (let i = 0; i < 10; i++) control("tick-stage");
    expect(mixed()).toEqual({ frame: 239, playing: false });
    store.send({ type: "set-reply-modulus", modulus: 7 });
    expect(store.getState().replyModulus).toBe(7);
    expect(mixed().frame).toBe(239);
    store.send({ type: "set-reply-modulus", modulus: 0 });
    expect(store.getState().replyModulus).toBe(7);
    control("toggle");
    expect(mixed()).toEqual({ frame: 0, playing: true });
    expect(image()).toBe(initialImage);
  });
});

describe("step-through figures", () => {
  it("plays to the last frame, stops there, and restarts on the next play", () => {
    let state = initialState("#/notes/capri-centi-explained");
    expect(state.explainers.split).toEqual({ step: 0, playing: false });
    expect(transition(state, { type: "control-explainer", id: "split", action: "tick" })).toBe(state);
    state = transition(state, { type: "control-explainer", id: "split", action: "toggle" });
    const last = state.explainers.split.step + 9;
    for (let i = 0; i < 20; ++i) state = transition(state, { type: "control-explainer", id: "split", action: "tick" });
    expect(state.explainers.split).toEqual({ step: last, playing: false });
    state = transition(state, { type: "control-explainer", id: "split", action: "toggle" });
    expect(state.explainers.split).toEqual({ step: 0, playing: true });
  });

  it("clamps a chosen frame and pauses", () => {
    const playing = transition(initialState(""), { type: "control-explainer", id: "split", action: "toggle" });
    expect(transition(playing, { type: "set-explainer-step", id: "split", step: 99 }).explainers.split).toEqual({ step: 9, playing: false });
    expect(transition(playing, { type: "set-explainer-step", id: "split", step: Number.NaN }).explainers.split.step).toBe(0);
    expect(transition(playing, { type: "control-explainer", id: "split", action: "previous" }).explainers.split).toEqual({ step: 0, playing: false });
  });
});

describe("SSMax gap choice", () => {
  it("accepts only the offered gaps", () => {
    const start = initialState("#/notes/capri-centi-explained");
    expect(start.ssmaxGap).toBe(1.5);
    expect(transition(start, { type: "set-ssmax-gap", gap: 1 }).ssmaxGap).toBe(1);
    expect(transition(start, { type: "set-ssmax-gap", gap: 3 })).toBe(start);
  });
});
