// The air in the street: a breeze from behind the washing, gusts, and what a hand stirs up

import { perlin3d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';

/** Cells the noise repeats after, along each axis. */
const CELLS = 16;

const Weather = d.struct({
  /** The breeze everywhere, in metres a second. */
  breeze: d.vec3f,
  /** How far the noise has blown past, in its cells. */
  drift: d.vec3f,
  rough: d.f32,
  /** What the pointer stirs: where, and how fast. */
  puffAt: d.vec3f,
  puff: d.vec3f,
});

export function createWind(root: TgpuRoot) {
  const weather = root.createUniform(Weather);
  const cache = perlin3d.staticCache({ root, size: d.vec3u(CELLS) });
  const state = {
    breeze: d.vec3f(),
    drift: d.vec3f(),
    rough: 1,
    puffAt: d.vec3f(0, 0, 0),
    puff: d.vec3f(),
  };

  /** The wind at a point, in metres a second. */
  const at = (point: d.v3f) => {
    'use gpu';
    const w = weather.$;
    const p = point * d.vec3f(0.55, 0.8, 0.7) - w.drift + 8;
    // One slow swell the whole line leans with, and the eddies that ripple along it
    const swell = perlin3d.sample(p * 0.5 + d.vec3f(0, 3.3, 0));
    const eddy = d.vec3f(
      perlin3d.sample(p * 1.3 + d.vec3f(5.2, 0, 1)),
      perlin3d.sample(p * 1.3 + d.vec3f(1, 9.1, 0)),
      perlin3d.sample(p * 1.3 + d.vec3f(0, 2, 3.7)),
    );
    const near = (point - w.puffAt) * d.vec3f(1, 1, 0.45);
    const stirred = w.puff * std.exp(-std.dot(near, near) * 3.5);
    return w.breeze * (0.75 + swell * 1.5) + eddy * w.rough + stirred;
  };

  return {
    at,
    inject: () => cache.inject(),
    state,
    /** Blows the noise along and uploads the weather. */
    write(dt: number) {
      const { drift, breeze } = state;
      drift.x = (drift.x + breeze.x * dt * 0.5 + dt * 0.1) % CELLS;
      drift.y = (drift.y + breeze.y * dt * 0.4) % CELLS;
      drift.z = (drift.z + breeze.z * dt * 0.6 + dt * 0.15) % CELLS;
      weather.write(state);
    },
    destroy: () => cache.destroy(),
  };
}

export type Wind = ReturnType<typeof createWind>;
