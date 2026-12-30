// Guilloche: bands of interlaced threads, solved for the threads nearest a pixel

import { d, std, tgpu } from 'typegpu';
import { over, stroke } from './engrave.ts';

const TAU = Math.PI * 2;

/**
 * Coverage of a band of `threads` sine threads, evenly out of phase, that swing to -1 and 1 of
 * `across`. A thread is where `across = sin(along + phase)`, so the phases of the two threads
 * through a point are its arcsine and that arcsine's mirror, and the distance to the nearest
 * thread is how far those are from a multiple of the phase between threads. The cost is the same
 * for any number of them.
 *
 * `perAcross` and `perAlong` are how much each coordinate changes in a pixel, `half` half a
 * thread's width in pixels.
 */
export const weave = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((across, along, perAcross, perAlong, threads, half) => {
  'use gpu';
  if (std.abs(across) >= 1) {
    return d.f32(0);
  }

  const rate = threads / TAU;
  const rise = std.asin(across);
  const steep = perAcross / std.sqrt(std.max(1 - across * across, 0.0025));
  const per = std.length(d.vec2f(steep, perAlong)) * rate;
  const up = (rise - along) * rate;
  const down = (Math.PI - rise - along) * rate;
  const ink = over(
    stroke(std.abs(up - std.round(up)) / per, half),
    stroke(std.abs(down - std.round(down)) / per, half),
  );
  // Threads closer than two pixels print as their tone
  const tone = std.min(half * per * 3, 0.85);
  return std.mix(ink, tone, std.smoothstep(0.3, 0.55, per));
});

/** A ring of `weave`: round `radius`, `swing` to each side, with `petals` swings round a turn. */
export const ring = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((r, angle, pixel, radius, swing, petals, threads, half) => {
  'use gpu';
  // Wound tight, a ring is only as wide as the thread that carries it
  const wide = std.max(swing, 1e-4);
  if (swing < pixel) {
    return d.f32(0);
  }

  return weave(
    (r - radius) / wide,
    angle * petals,
    pixel / wide,
    (pixel * petals) / std.max(r, 1e-3),
    threads,
    half,
  );
});
