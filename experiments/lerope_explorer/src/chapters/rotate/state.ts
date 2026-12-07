// Chapter 1: one 2D chunk, turned by its position. Pure state and reducer.

import { approach } from '../../kernel/ease';
import type { Msg } from '../../kernel/messages';

export interface RotateState {
  /** Position of the query and of the key, in tokens. */
  s: number;
  t: number;
  /** Angle turned per token, θ, in radians. */
  theta: number;
  /** Angle between the content of q and of k before any rotation, in radians. */
  gap: number;
  /** Displayed angles, eased toward s·θ and gap + t·θ. */
  qAngle: number;
  kAngle: number;
}

export type RotateMsg =
  | { type: 'rotate/set'; field: 's' | 't' | 'theta' | 'gap'; value: number }
  | { type: 'rotate/shift'; by: number }
  | { type: 'rotate/reset' };

export function initialRotate(): RotateState {
  const theta = 0.5;
  const s = 2;
  const t = 9;
  const gap = 0.9;
  return { s, t, theta, gap, qAngle: s * theta, kAngle: gap + t * theta };
}

export function targetAngles(state: RotateState): { q: number; k: number } {
  return { q: state.s * state.theta, k: state.gap + state.t * state.theta };
}

export function reduceRotate(state: RotateState, msg: Msg): RotateState {
  switch (msg.type) {
    case 'rotate/set': {
      const v = msg.value;
      if (msg.field === 's' || msg.field === 't') {
        return { ...state, [msg.field]: Math.round(Math.min(20, Math.max(0, v))) };
      }
      if (msg.field === 'theta') return { ...state, theta: Math.min(1.2, Math.max(0.05, v)) };
      return { ...state, gap: v };
    }
    case 'rotate/shift': {
      // Shift both positions together, so the gap t − s is kept; refuse a shift off the range.
      const s = state.s + msg.by;
      const t = state.t + msg.by;
      if (s < 0 || t < 0 || s > 20 || t > 20) return state;
      return { ...state, s, t };
    }
    case 'rotate/reset':
      return initialRotate();
    case 'tick': {
      const target = targetAngles(state);
      const qAngle = approach(state.qAngle, target.q, msg.dt);
      const kAngle = approach(state.kAngle, target.k, msg.dt);
      if (qAngle === state.qAngle && kAngle === state.kAngle) return state;
      return { ...state, qAngle, kAngle };
    }
    default:
      return state;
  }
}
