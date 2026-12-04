import { describe, expect, it, vi } from "vitest";
import { articlesFor, initialState, routeFromHash, routeToHash, transition } from "./core.ts";
import { capriNormMask, embeddingNormBits, noResidualGain, preReluNorm } from "./mask-results.ts";
import { createStore } from "./store.ts";

const normalizationId = "normalization-order-and-residual-scaling-matter";
const normalization = "#/notes/" + normalizationId;
const embeddingId = "capri-norm-embedding-scale";
const embedding = "#/notes/" + embeddingId;
const attentionNormId = "capri-milli-attention-normalization-order";
const attentionNorm = "#/notes/" + attentionNormId;
const milli = "#/notes/capri-milli-attention-ablations";
const division = "#/notes/modular-division-mod-97";

describe("navigation", () => {
  it.each(["#/", "#/topic/experiments", "#/topic/methods", attentionNorm, normalization, embedding, division])(
    "round-trips %s",
    (hash) => expect(routeToHash(routeFromHash(hash))).toBe(hash),
  );

  it.each(["", "#/notes/unknown", "#/topic/unknown", milli])(
    "opens the journal for %j",
    (hash) => expect(routeFromHash(hash)).toEqual({ page: "journal", filter: "all" }),
  );

  it("filters the catalog by topic", () => {
    expect(articlesFor("all")).toHaveLength(4);
    expect(articlesFor("experiments").map((article) => article.id)).toEqual([attentionNormId, normalizationId]);
    expect(articlesFor("methods").map((article) => article.id)).toEqual([embeddingId, "modular-division-mod-97"]);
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
  it("locks the three rejected norms off and the two before-scale norms on", () => {
    const initial = initialState(attentionNorm);
    const toggleSum = { type: "toggle-division-attention-norm", bit: 4 } as const;
    const toggleOutput = { type: "toggle-division-attention-norm", bit: 2 } as const;
    const scoresAfter = { type: "set-division-attention-mode", site: "scores", choice: 2048 } as const;
    expect(initial.divisionAttention).toEqual({ depth: 64, locked: true, mask: 12290 });
    expect(transition(initial, toggleSum)).toBe(initial);
    expect(transition(initial, toggleOutput)).toBe(initial);
    expect(transition(initial, scoresAfter)).toBe(initial);
    const exploring = transition(initial, { type: "set-division-attention-lock", locked: false });
    const after = transition(exploring, scoresAfter);
    const sum = transition(after, toggleSum);
    const skip = transition(sum, { type: "toggle-division-attention-norm", bit: 32 });
    const scaled = transition(skip, { type: "toggle-division-attention-norm", bit: 256 });
    expect(scaled.divisionAttention.mask).toBe(6438);
    const projectedValue = transition(scaled, { type: "toggle-division-attention-norm", bit: 64 });
    const outputOff = transition(projectedValue, toggleOutput);
    const locked = transition(outputOff, { type: "set-division-attention-lock", locked: true });
    expect(locked.divisionAttention).toEqual({ depth: 64, locked: true, mask: 12354 });
    expect(transition(locked, { type: "toggle-division-attention-norm", bit: 32 })).toBe(locked);
    const unlocked = transition(locked, { type: "set-division-attention-lock", locked: false });
    expect(transition(unlocked, toggleSum).divisionAttention.mask).toBe(12358);
    expect(scaled.attentionNormDepth).toBe("all");
    const journal = transition(scaled, { type: "show-journal" });
    expect(transition(journal, { type: "location-changed", hash: attentionNorm }).divisionAttention).toEqual(initial.divisionAttention);
  });

  it("chooses exclusive projected Q/K and score modes and keeps input switches independent", () => {
    const initial = initialState(attentionNorm);
    const valueInput = transition(initial, { type: "toggle-division-attention-norm", bit: 1537 });
    expect(valueInput.divisionAttention.mask & 1537).toBe(1537);
    const queryInput = transition(valueInput, { type: "toggle-division-attention-norm", bit: 1536 });
    expect(queryInput.divisionAttention.mask & 1537).toBe(1);
    const separated = transition(queryInput, { type: "set-division-attention-mode", site: "projected-qk", choice: 24 });
    expect(separated.divisionAttention.mask & (24 | 4096)).toBe(24);
    const exploring = transition(separated, { type: "set-division-attention-lock", locked: false });
    const after = transition(exploring, { type: "set-division-attention-mode", site: "scores", choice: 2048 });
    expect(after.divisionAttention.mask & (2048 | 8192)).toBe(2048);
    const raw = transition(after, { type: "set-division-attention-mode", site: "scores", choice: 0 });
    expect(raw.divisionAttention.mask & (2048 | 8192)).toBe(0);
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

  it("switches the Capri-Milli replay budget and restores it on a new article visit", () => {
    const store = createStore(initialState(normalization));
    expect(store.getState().milliPasses).toBe(3);
    store.send({ type: "set-milli-passes", passes: 1 });
    expect(store.getState().milliPasses).toBe(1);
    store.send({ type: "location-changed", hash: normalization });
    expect(store.getState().milliPasses).toBe(1);
    store.send({ type: "location-changed", hash: division });
    store.send({ type: "location-changed", hash: normalization });
    expect(store.getState().milliPasses).toBe(3);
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
