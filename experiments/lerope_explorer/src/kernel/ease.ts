// Exponential approach: move a displayed value toward its target by a time step. Pure, so the
// reducer can call it on every tick, and it snaps once the value is within float noise.

export function approach(value: number, target: number, dt: number, rate = 9): number {
  const next = target + (value - target) * Math.exp(-rate * dt);
  return Math.abs(next - target) < 1e-7 ? target : next;
}
