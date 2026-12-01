import { describe, expect, it, vi } from "vitest";
import { startBrowser } from "./browser.ts";
import { articlesFor, initialState, routeFromHash, routeToHash, transition } from "./core.ts";
import { capriNormMask, embeddingNormBits, noResidualGain, preReluNorm, sweepCap } from "./mask-results.ts";
import { createStore } from "./store.ts";

const normalizationId = "normalization-order-and-residual-scaling-matter";
const normalization = "#/notes/" + normalizationId;
const division = "#/notes/modular-division-mod-97";

describe("navigation", () => {
  it.each(["#/", "#/topic/experiments", "#/topic/methods", normalization, division])(
    "round-trips %s",
    (hash) => expect(routeToHash(routeFromHash(hash))).toBe(hash),
  );

  it.each(["", "#/notes/unknown", "#/topic/unknown"])(
    "opens the journal for %j",
    (hash) => expect(routeFromHash(hash)).toEqual({ page: "journal", filter: "all" }),
  );

  it("filters the catalog by topic", () => {
    expect(articlesFor("all")).toHaveLength(2);
    expect(articlesFor("experiments").map((article) => article.id)).toEqual([normalizationId]);
    expect(articlesFor("methods").map((article) => article.id)).toEqual(["modular-division-mod-97"]);
  });

  it.each([true, false])("updates the previous article address (on startup: %s)", (onStartup) => {
    const previousHash = "#/notes/normalization-order-matters";
    const host = Object.assign(new EventTarget(), {
      location: { hash: onStartup ? previousHash : division },
      history: { replaceState: vi.fn(), pushState: vi.fn() },
      document: { title: "" },
      scrollTo: vi.fn(),
    });
    const store = startBrowser(host as unknown as Window);
    if (!onStartup) {
      host.location.hash = previousHash;
      host.dispatchEvent(new Event("hashchange"));
    }

    expect(store.getState().route).toEqual({ page: "article", id: normalizationId });
    expect(host.history.replaceState).toHaveBeenCalledExactlyOnceWith(null, "", normalization);
    expect(host.history.pushState).not.toHaveBeenCalled();
    expect(host.document.title).toBe("Normalization order and residual scaling matter | Field Notes");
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
  it("starts at capri-norm, toggles a site, and resets the mask at the chosen depth", () => {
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
  it("changes either operand or selects both in one division message", () => {
    const initial = initialState(division);
    expect(initial.division).toEqual({ numerator: 1, denominator: 2 });
    const newDenominator = transition(initial, { type: "set-division", operands: { denominator: 3 } });
    expect(newDenominator.division).toEqual({ numerator: 1, denominator: 3 });
    const selected = transition(newDenominator, { type: "set-division", operands: { numerator: 4, denominator: 5 } });
    expect(selected.division).toEqual({ numerator: 4, denominator: 5 });
    expect(selected.maskGrid).toBe(initial.maskGrid);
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

describe("training curves", () => {
  it("records a curve selection, display metric, and loaded samples", () => {
    const initial = initialState(normalization);
    const selection = { comparison: 2, depth: 128, seed: 23 } as const;
    const selected = transition(initial, { type: "select-training-curve", selection });
    const loss = transition(selected, { type: "set-curve-metric", metric: "loss" });
    const curves = [[{ step: 10, correct: 900, loss: 0.5 }], []];
    const loaded = transition(loss, { type: "training-curves-loaded", key: "2/128/23", curves });
    expect(loaded.training).toMatchObject({ ...selection, metric: "loss", loaded: { key: "2/128/23", curves } });
  });

  it("plays from zero, pauses on seek, and ignores a tick while paused", () => {
    const initial = initialState(normalization);
    const playing = transition(initial, { type: "toggle-curve-playback" });
    expect(playing.training).toMatchObject({ update: 0, playing: true });
    const advanced = transition(playing, { type: "advance-training-curve", update: 40 });
    expect(advanced.training).toMatchObject({ update: 40, playing: true });
    expect(transition(advanced, { type: "toggle-curve-playback" }).training).toMatchObject({ update: 40, playing: false });
    const sought = transition(advanced, { type: "seek-training-curve", update: 70 });
    expect(sought.training).toMatchObject({ update: 70, playing: false });
    expect(transition(sought, { type: "advance-training-curve", update: 80 })).toBe(sought);
    const ended = transition(advanced, { type: "advance-training-curve", update: sweepCap });
    expect(ended.training).toMatchObject({ update: sweepCap, playing: false });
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
