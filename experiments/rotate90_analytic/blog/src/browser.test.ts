import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("the animation loop", () => {
  it("survives a display frame that began before the loop woke", async () => {
    // The browser hands a display frame the moment the frame began, which is often a little before
    // the `performance.now()` the loop read when it woke. That first step must move nothing, and
    // the loop must still ask for the next frame: an unchanged state wakes no subscriber.
    const frames: FrameRequestCallback[] = [];
    const now = 1000;
    vi.stubGlobal("document", { documentElement: { dataset: { route: "/notes/capri-micro-dirichlet-clocks" } } });
    vi.stubGlobal("matchMedia", () => ({ matches: false }));
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => frames.push(callback));
    vi.spyOn(performance, "now").mockReturnValue(now);
    const { browserStore, send, startMotions } = await import("./browser.ts");
    startMotions();
    send({ type: "play-motion", id: "roots" });
    expect(frames.length).toBe(1);

    frames.shift()!(now - 5);
    expect(browserStore().getState().motions.roots).toEqual({ frame: 0, target: 96 });
    expect(frames.length).toBe(1);

    // 50 ms later Figure 1, at 16 arrows a second, has laid 0.8 of an arrow.
    frames.shift()!(now + 45);
    expect(browserStore().getState().motions.roots.frame).toBeCloseTo(0.8);
    expect(frames.length).toBe(1);
  });
});
