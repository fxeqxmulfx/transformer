// Frame counts of the step-through figures that share one playback slice in the store.
import { splitFrames } from "./writer-split.ts";
import { leropeFrames } from "./lerope-dials.ts";
import { ssmaxFrames } from "./ssmax-fade.ts";
import { normSites } from "./norm-sites.ts";
import { initFrames } from "./init-draws.ts";
import { adamFrames } from "./adamw-steps.ts";
import { precisionFrames } from "./precision-bits.ts";
import { tileCutFrames } from "./tile-cut.ts";
import { passFrames } from "./two-passes.ts";
import { placeFrames } from "./row-places.ts";
import { drawFrames } from "./draw-steps.ts";

export const explainerFrames = {
  split: splitFrames.length,
  lerope: leropeFrames.length,
  ssmax: ssmaxFrames.length,
  norms: normSites.length,
  init: initFrames.length,
  adamw: adamFrames.length,
  precision: precisionFrames.length,
  tiles: tileCutFrames.length,
  passes: passFrames.length,
  places: placeFrames.length,
  drawing: drawFrames.length,
} as const;

export type ExplainerId = keyof typeof explainerFrames;

export interface Playback {
  readonly step: number;
  readonly playing: boolean;
}

export const explainerIds = Object.keys(explainerFrames) as ExplainerId[];

/** The last frame index of a figure. */
export function lastFrame(id: ExplainerId): number {
  return explainerFrames[id] - 1;
}

export function clampFrame(id: ExplainerId, step: number): number {
  if (!Number.isFinite(step)) return 0;
  return Math.min(lastFrame(id), Math.max(0, Math.round(step)));
}

export type PlaybackAction = "toggle" | "tick" | "previous" | "next";

/** Play restarts a finished figure; a tick advances only while playing and stops on the last frame. */
export function playbackStep(id: ExplainerId, playback: Playback, action: PlaybackAction): Playback {
  const last = lastFrame(id);
  switch (action) {
    case "toggle":
      return { step: playback.step === last && !playback.playing ? 0 : playback.step, playing: !playback.playing };
    case "tick": {
      if (!playback.playing) return playback;
      const step = Math.min(last, playback.step + 1);
      return { step, playing: step < last };
    }
    case "previous":
    case "next":
      return { step: clampFrame(id, playback.step + (action === "next" ? 1 : -1)), playing: false };
  }
}
